"""Continuous AlphaZero self-play from pre-search Level 5 checkpoints."""
import argparse
from collections import Counter
import fcntl
import gzip
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import shutil

import torch

from . import az_search
from .phase1_monitor import read_json
from .phase3_loop import save_status
from .az_benchmark import INTERVAL, run as level_benchmark
from .phase3_round import collect_games, independent_holdout, position_group, publish
from .phase3_selfplay import fit, replay_dir, selfplay_net
from .train_level1 import sha256
from .training_monitor import atomic_json


RUN_DIR = "phase3-az-restart"


def initial_models(course):
    entries = read_json(course / "phase2-mcts/plan.json")["models"]
    models = {}
    for arch, update in (("mlp", 37), ("cnn32", 14)):
        entry = entries[arch]
        path = Path(entry["checkpoint"])
        if (entry["level"] != 5 or entry["update"] != update or path.name != "qualified.pt"
                or sha256(path) != entry["sha256"]):
            raise ValueError(f"Wrong pre-MCTS source for {arch}")
        models[arch] = dict(checkpoint=str(path), sha256=entry["sha256"], update=update, mode="direct")
    return models


def loop_positions(previous, arch):
    for path in sorted((replay_dir(previous) / f"{arch}-games").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            game = json.load(stream)
        for ply, record in enumerate(game["visits"], len(game["opening"])):
            if record["direct_repeat"]:
                yield game["moves"][:ply]
                break


def make_plan(course, number, models, sources):
    seed = 90310000 + 10000 * number
    root = course / RUN_DIR
    previous = root / f"round-{number-1:02d}"
    recent = [read_json(root / f"round-{n:02d}/plan.json")["selfplay_openings"][40:120]
              for n in range(max(1, number-3), number)]
    fresh = independent_holdout(seed, 80, recent, effective_walls=True, route_guidance=True)
    more = independent_holdout(seed+1, 64, [fresh], require_walls=True, effective_walls=True,
                               wider_wall_starts=True, route_guidance=True)
    plan = dict(protocol="az-restart-v1", teacher=az_search.MODE, round=number, models=models,
                training_sources=sources, games_per_arch=200, seed_offset=seed, simulations=64,
                root_noise_fraction=.25, root_noise_concentration=10., noise_plies=12,
                temperature_by_ply=[[12, 1.], [24, .5]], final_temperature=0.,
                repetition_limit=3, evaluation_openings=[])
    for arch, entry in sources.items():
        net = selfplay_net(arch, entry["checkpoint"], entry["sha256"])
        starts = [()] * 40 + list(fresh)
        pairs = {}
        used = set()
        # Revisit actual trouble spots from the preceding round alongside fresh positions.
        roots = [(), ("e2",)]
        roots.extend(islice(loop_positions(previous, arch), 12))
        for moves in [*roots, *more, *fresh]:
            state, seen = az_search.opening_history(moves)
            key = position_group(moves)
            if key in used:
                continue
            choices, direct, _, forced = az_search.root_candidates(state, net, seen)
            if forced is not None or len(choices) < 2:
                continue
            first = direct if direct in choices else choices[0]
            pawns = sorted((a for a in choices if a < 81),
                           key=lambda a: (state.apply(a).distance(state.turn), a))
            walls = [a for a in choices if a >= 81]
            order = pawns if pawns and first != pawns[0] else walls + pawns
            other = next((a for a in order if a != first), None)
            if other is None:
                continue
            used.add(key)
            pairs[str(len(starts))] = [first, other]
            starts.extend([state.apply(a).history for a in (first, other)])
            if len(pairs) == 40:
                break
        if len(starts) != 200:
            raise ValueError(f"Only {len(pairs)} comparable roots for {arch}")
        plan["mlp_openings" if arch == "mlp" else "selfplay_openings"] = starts
        plan["mlp_branch_pairs" if arch == "mlp" else "branch_pairs"] = pairs
    return plan


def diagnostics(folder, pairs):
    totals, visits, moves = Counter(), Counter(), Counter()
    winners = []
    for index in range(200):
        with gzip.open(folder / f"game-{index:03d}.json.gz", "rt") as stream:
            game = json.load(stream)
        rows = game["visits"]
        totals["positions"] += len(rows)
        totals["direct_repeat"] += sum(r["direct_repeat"] for r in rows)
        totals["third_visit_games"] += any(r["third_visit"] for r in rows)
        totals["must_wall"] += sum(r["must_wall"] for r in rows)
        totals["searched"] += sum(sum(n for _, n in r["counts"]) == 64 for r in rows)
        if not game["opening"]:
            moves[game["moves"][0]] += 1
            visits.update(dict(rows[0]["counts"]))
        winners.append(game["winner"])
    totals["decisive_pairs"] = sum(bool(winners[i] and winners[i+1] and winners[i] != winners[i+1])
                                  for i in map(int, pairs))
    return dict(**totals, first_moves=dict(moves), first_visits=dict(visits))


def configure_replay_storage(out, storage):
    location = out / "replay-storage.json"
    target = storage / out.name
    if location.exists():
        if replay_dir(out) != target:
            raise ValueError(f"Replay storage changed for {out.name}")
        return
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(out.glob("*-games/game-*.json.gz")):
        destination = target / source.relative_to(out)
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():
            temp = destination.with_suffix(".tmp")
            shutil.copyfile(source, temp)
            temp.replace(destination)
        if sha256(source) != sha256(destination):
            raise ValueError(f"Replay copy failed validation: {source}")
    atomic_json(location, {"directory": str(target)})


def run(course, workers=None, replay_root=None):
    root = course / RUN_DIR
    root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
    context = multiprocessing.get_context("forkserver")
    models = initial_models(course)
    progress = root / "loop.json"
    with (course / "phase3-selfplay/.loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(progress) or dict(round=1, models=models, training_sources=models,
                                            run_dir=RUN_DIR)
        workers = workers if workers is not None else state.get("workers", 2)
        if workers < 1:
            raise ValueError("Workers must be positive")
        state["workers"] = workers
        if replay_root is not None:
            storage = replay_root.resolve() / course.name / RUN_DIR
            if state.get("replay_storage", str(storage)) != str(storage):
                raise ValueError("This run already uses a different replay storage directory")
            state["replay_storage"] = str(storage)
        storage = Path(state["replay_storage"]) if "replay_storage" in state else None
        state.update(round_evaluation="level_benchmark", benchmark_interval=INTERVAL)
        state.pop("full_arena_interval", None)
        if state["models"] != models:
            raise ValueError("Restart sources changed")
        try:
            while True:
                number = state["round"]
                state.update(status="running", pid=os.getpid())
                state.pop("error", None)
                save_status(course, progress, state)
                out = root / f"round-{number:02d}"
                out.mkdir(exist_ok=True)
                if storage is not None:
                    configure_replay_storage(out, storage)
                sources = state["training_sources"]
                plan = read_json(out / "plan.json")
                if not plan:
                    plan = make_plan(course, number, models, sources)
                    atomic_json(out / "plan.json", plan)
                if plan["training_sources"] != sources or plan["models"] != models or plan["round"] != number:
                    raise ValueError("Frozen round lineage changed")
                phase = dict(round=number, status="selfplay", teacher=az_search.MODE,
                             games_per_arch=200, simulations=64, run_dir=RUN_DIR)
                publish(course, phase)
                folders = collect_games(course, out, plan, context, workers, phase, worker_threads=1)
                phase.update(status="training", training={})
                publish(course, phase)
                candidates, advanced = {}, {}
                for arch, entry in sources.items():
                    path = out / f"{arch}-round{number:02d}.pt"
                    report = out / f"{arch}-training.json"
                    evidence = read_json(report)
                    if not evidence or not path.is_file():
                        device = "cuda" if arch == "cnn32" and torch.cuda.is_available() else "cpu"
                        native = replay_dir(out) / path.name
                        evidence = fit(arch, entry["checkpoint"], entry["sha256"], folders[arch], 200,
                                       native, device, teacher=az_search.MODE, conservative=True)
                        if native != path:
                            temp = path.with_suffix(".publish.tmp")
                            shutil.copyfile(native, temp)
                            temp.replace(path)
                        pairs = plan["mlp_branch_pairs" if arch == "mlp" else "branch_pairs"]
                        evidence["exploration"] = diagnostics(folders[arch], pairs)
                        evidence["checkpoint_sha256"] = sha256(path)
                        atomic_json(report, evidence)
                    if (evidence["source_sha256"] != entry["sha256"]
                            or sha256(path) != evidence["checkpoint_sha256"]):
                        raise ValueError("Fitted checkpoint or source changed")
                    phase["training"][arch] = evidence
                    candidates[arch] = dict(checkpoint=str(path), sha256=evidence["checkpoint_sha256"],
                                            mode=az_search.MODE, update=number)
                    if evidence["outcomes"].get("natural") == 200:
                        advanced[arch] = candidates[arch]
                    publish(course, phase)
                receipt = dict(round=number, games=400, status="trained", advanced=list(advanced))
                atomic_json(out / "trained.json", dict(**receipt, candidates=candidates, training=phase["training"]))
                phase.update(status="trained")
                publish(course, phase)
                if number % INTERVAL == 0:
                    level_benchmark(course, out, number, workers)
                state.update(round=number+1, last_completed=receipt, training_sources=sources | advanced)
                save_status(course, progress, state)
        except Exception as exc:
            state.update(status="failed", error=str(exc))
            save_status(course, progress, state)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--replay-root", type=Path)
    args = parser.parse_args()
    run(args.course.resolve(), args.workers, args.replay_root)
