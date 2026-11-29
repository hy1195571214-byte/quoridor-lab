"""Run a full Arena including the guarded checkpoints of a completed self-play round."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from .phase1_monitor import read_json
from .phase1_final_arena import ARENA_SEED
from .phase3_evaluation import merge_shards, play_match, write_match
from .phase3_round import HOLDOUT_OPENINGS, canonical_position, independent_holdout, position_group, replay_positions
from .phase3_selfplay import SIMULATIONS, replay_dir
from .route_wall_arena import publish, summarize, verify_additions
from .rules import Action, State
from .train_level1 import sha256
from .training_monitor import atomic_json


SHARD_OPENINGS = 20
ENGINE_MODULES = (
    "az_search", "endgame_features", "fast_observation", "goal_defense", "level1_arena", "mcts", "opponents",
    "phase1_final_arena", "phase3_evaluation", "phase3_selfplay", "rules", "search", "search_demonstrations",
    "train_level1", "train_phase1",
)


def engine_identity():
    package = Path(__file__).parent
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": str(torch.__version__),
            "modules": {name: sha256(package / f"{name}.py") for name in ENGINE_MODULES}}


def prior_snapshot(root, number, locked_round):
    engine = engine_identity()
    if locked_round is None:
        rounds = (int(path.name.removeprefix("round-")) for path in root.glob("round-*")
                  if path.name.removeprefix("round-").isdigit() and (path / "verified.json").is_file()
                  and read_json(path / "engine.json") == engine)
        locked_round = max((n for n in rounds if n < number), default=0)
    if not locked_round:
        return None
    folder = root / f"round-{locked_round:02d}"
    digest = sha256(folder / "results.json")
    if read_json(folder / "verified.json").get("results_sha256") != digest:
        raise ValueError("The prior full Arena results changed after verification")
    if read_json(folder / "engine.json") != engine:
        raise ValueError("The prior full Arena used a different evaluation engine")
    plan = read_json(folder / "plan.json")
    if len(plan.get("openings", [])) != HOLDOUT_OPENINGS or plan.get("simulations") != SIMULATIONS:
        raise ValueError("The prior full Arena used a different schedule")
    return plan, dict(round=locked_round, results_sha256=digest, plan_sha256=sha256(folder / "plan.json"))


def fitted_lineage(round_dir, plan, arch):
    root = round_dir.parent
    folder = round_dir
    while True:
        yield folder, plan
        source = plan.get("training_sources", {}).get(arch, plan["models"][arch])
        checkpoint = Path(source["checkpoint"])
        parent = checkpoint.parent
        if parent.parent != root:
            return
        if (not parent.name.startswith("round-") or not parent.name.removeprefix("round-").isdigit()
                or int(parent.name.removeprefix("round-")) >= int(folder.name.removeprefix("round-"))
                or checkpoint.name != f"{arch}-{parent.name.replace('-', '')}.pt"):
            raise ValueError("The training checkpoint lineage is inconsistent")
        if not checkpoint.is_file() or sha256(checkpoint) != source["sha256"]:
            raise ValueError("A training ancestor's checkpoint changed")
        folder, plan = parent, read_json(parent / "plan.json")


def lineage_overlap(round_dir, plan, positions):
    """Scan all fitted ancestors for the reserved positions using bounded memory."""
    initial = State()
    deepest = max(len(key[1][1]) for key in positions)
    actions = {}
    affected = positions & {canonical_position(initial.turn, initial.pawns, initial.walls)}
    recorded = {}
    fingerprints = hashlib.sha256()
    games = 0
    for arch in plan["models"]:
        rounds = recorded[arch] = []
        for folder, ancestor in fitted_lineage(round_dir, plan, arch):
            rounds.append(int(folder.name.removeprefix("round-")))
            journal = replay_dir(folder) / f"{arch}-games"
            for index in range(ancestor["games_per_arch"]):
                path = journal / f"game-{index:03d}.json.gz"
                encoded = path.read_bytes()
                fingerprints.update(hashlib.sha256(encoded).digest())
                game = json.loads(gzip.decompress(encoded))
                pawns, walls, turn = list(initial.pawns), [], initial.turn
                for notation in game["moves"]:
                    if notation not in actions:
                        actions[notation] = Action.parse(notation)
                    move = actions[notation]
                    if move.kind == "move":
                        pawns[turn - 1] = (move.row, move.col)
                    else:
                        walls.append((move.kind, move.row, move.col))
                        if len(walls) > deepest:
                            break
                        walls.sort()
                    turn = 3 - turn
                    key = canonical_position(turn, tuple(pawns), tuple(walls))
                    if key in positions:
                        affected.add(key)
                games += 1
    return affected, dict(rounds=recorded, games=games, replay_sha256=fingerprints.hexdigest(),
                          excluded_positions=len(affected))


def trained_round_openings(round_dir, plan, seed, banks, trained, previous):
    prior = previous[0]["openings"] if previous else []
    standard = independent_holdout(seed, 2 * HOLDOUT_OPENINGS, [*banks, prior], excluded_positions=trained)
    extra = independent_holdout(seed + 1, 2 * HOLDOUT_OPENINGS, [*banks, prior, standard],
                                excluded_positions=trained, wall_count=3)
    positions = {position_group(opening) for opening in [*prior, *standard, *extra]}
    affected, audit = lineage_overlap(round_dir, plan, positions)
    forbidden = affected | {position_group(opening) for bank in banks for opening in bank}
    indices = [i for i, opening in enumerate(prior) if position_group(opening) not in forbidden]
    retained = set(indices)
    fresh = [opening for opening in [*standard, *extra] if position_group(opening) not in affected]
    if len(fresh) + len(retained) < HOLDOUT_OPENINGS:
        raise ValueError("Not enough Arena openings are independent of the training lineage")
    reuse = {**previous[1], "opening_indices": indices} if previous else None
    if not retained:
        return fresh[:HOLDOUT_OPENINGS], reuse, audit
    replacements = iter(fresh)
    openings = [opening if i in retained else next(replacements) for i, opening in enumerate(prior)]
    return openings, reuse, audit


def plan_for_round(course, number, locked_round=None, run_dir="phase3-selfplay"):
    base = course / "wall-defense" / "cnn-route-checked-full-arena"
    roster = read_json(base / "plan.json")
    verification = read_json(base / "verified.json")
    if verification.get("results_sha256") != sha256(base / "results.json"):
        raise ValueError("The verified full Arena roster no longer matches its results")

    round_dir = course / run_dir / f"round-{number:02d}"
    mode = "guarded" if run_dir == "phase3-selfplay" else "az-repetition"
    round_plan = read_json(round_dir / "plan.json")
    report_path = round_dir / "results.json"
    round_report = read_json(report_path)
    if round_report.get("status") == "evaluated":
        evaluation = read_json(round_dir / "evaluation-verified" / "plan.json")
        if not evaluation:
            evaluation = read_json(round_dir / "evaluation" / "plan.json")
    else:
        report_path = round_dir / "trained.json"
        round_report = read_json(report_path)
        evaluation = {}
    if (round_report.get("round") != number or round_report.get("status") not in {"evaluated", "trained"}
            or round_plan.get("teacher") != mode):
        raise ValueError("The guarded self-play round must have completed training")

    entrants = dict(roster["entrants"])
    candidates = []
    for arch in ("mlp", "cnn32"):
        checkpoint = round_dir / f"{arch}-round{number:02d}.pt"
        digest = sha256(checkpoint)
        if round_report["status"] == "evaluated":
            if ("guarded" not in round_report["results"][arch]
                    or evaluation["entries"][f"{arch}-az-guarded"] != [arch, str(checkpoint), digest, "guarded"]):
                raise ValueError(f"The evaluated {arch} checkpoint changed")
        elif round_report["candidates"][arch] != dict(checkpoint=str(checkpoint), sha256=digest, mode=mode,
                                                       update=number):
            raise ValueError(f"The fitted {arch} checkpoint changed")
        name = f"{arch}-selfplay-round-{number:02d}"
        entrants[name] = dict(arch=arch, checkpoint=str(checkpoint), sha256=digest, mode=mode,
                              selfplay_round=number)
        candidates.append(name)
    for entry in entrants.values():
        if "checkpoint" in entry and sha256(Path(entry["checkpoint"])) != entry["sha256"]:
            raise ValueError("An Arena entrant's checkpoint changed")

    trained = replay_positions(round_dir, round_plan)
    # These openings have never been used to train or qualify either candidate.
    banks = [roster["openings"], round_plan.get("evaluation_openings", []), evaluation.get("openings", [])]
    seed = 26_174_913 + number * 10_007
    previous = prior_snapshot(base.parent / "selfplay-full-arena", number, locked_round)
    reuse = None
    lineage = None
    if round_report["status"] == "trained":
        openings, reuse, lineage = trained_round_openings(round_dir, round_plan, seed, banks, trained, previous)
    elif previous:
        previous_plan, source = previous
        forbidden = trained | {position_group(opening) for bank in banks for opening in bank}
        previous_openings = previous_plan["openings"]
        retained = [index for index, opening in enumerate(previous_openings) if position_group(opening) not in forbidden]
        if retained:
            replacements = iter(independent_holdout(seed, HOLDOUT_OPENINGS - len(retained),
                                                    [*banks, previous_openings], excluded_positions=trained))
            keep = set(retained)
            openings = [opening if index in keep else next(replacements)
                        for index, opening in enumerate(previous_openings)]
            reuse = {**source, "opening_indices": retained}
    if reuse is None and lineage is None:
        openings = independent_holdout(seed, HOLDOUT_OPENINGS, banks, excluded_positions=trained)
    positions = {position_group(opening) for opening in openings}
    if len(positions) != HOLDOUT_OPENINGS or positions & trained:
        raise ValueError("The full Arena and self-play training share positions")

    # Evaluate the requested entrants first, then fill the old roster on the same opening bank.
    pairs = list(combinations([*candidates, *roster["entrants"]], 2))
    plan = dict(selfplay_round=number, openings=openings, entrants=entrants, audited=[*roster["audited"], *candidates],
                new_pairs=pairs, simulations=SIMULATIONS, base_plan_sha256=sha256(base / "plan.json"),
                round_result_sha256=sha256(report_path),
                independence=dict(distinct_openings=len(positions), training_positions=len(trained), actual_overlap=0))
    if reuse:
        plan["reuse"] = reuse
    if lineage:
        plan["independence"]["lineage"] = lineage
    return plan


def replay_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def play_arena_shard(pair, openings, entries, folder, offset=0, source=None, retained=()):
    target = folder / ("--".join(pair) + ".json")
    if source is None or (target.is_file() and target.with_suffix(".jsonl.gz").is_file()):
        return play_match(pair, openings, entries, folder, offset)
    keep = {i for i in retained if offset <= i < offset + len(openings)}
    if not keep:
        return play_match(pair, openings, entries, folder, offset)
    rows = [row for row in replay_rows(source) if row["seed"] - ARENA_SEED in keep]
    for i, opening in enumerate(openings, offset):
        if i not in keep:
            destination = folder / "replacements" / f"{i:03d}"
            destination.mkdir(parents=True, exist_ok=True)
            match = play_match(pair, [opening], entries, destination, i)
            rows.extend(replay_rows(match["replay"]))
    rows.sort(key=lambda row: (row["seed"], row["learner_player"]))
    counts = {name: Counter(opportunities=0, misses=0) for name in pair if name in entries}
    for row in rows:
        for name, value in counts.items():
            value.update(row["wall_defense"][name])
    return write_match(pair, openings, rows, counts, target, offset)


def reusable_replays(output, plan):
    source = plan.get("reuse")
    if not source:
        return {}, ()
    folder = output.parent / f"round-{source['round']:02d}"
    if (sha256(folder / "results.json") != source["results_sha256"]
            or sha256(folder / "plan.json") != source["plan_sha256"]):
        raise ValueError("The prior full Arena changed after the new schedule was frozen")
    old = read_json(folder / "plan.json")["entrants"]
    matches = read_json(folder / "results.json")["matches"]
    return {tuple(match["pair"]): match["replay"] for match in matches
            if all(plan["entrants"].get(name) == old[name] for name in match["pair"])}, source["opening_indices"]


def match_jobs(output, pairs, openings, entries, previous, retained):
    for pair in pairs:
        target = output / ("--".join(pair) + ".json")
        if target.is_file() and target.with_suffix(".jsonl.gz").is_file():
            yield pair, None, (pair, openings, entries, output)
            continue
        for offset in range(0, len(openings), SHARD_OPENINGS):
            folder = output / "shards" / f"{offset:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            yield pair, offset, (pair, openings[offset:offset + SHARD_OPENINGS], entries, folder, offset,
                                 previous.get(pair), retained)


def collect(output, plan, workers, record):
    openings = [tuple(opening) for opening in plan["openings"]]
    pairs = [tuple(pair) for pair in plan["new_pairs"]]
    entries = {name: (entry["arch"], entry["checkpoint"], entry["sha256"], entry["mode"])
               for name, entry in plan["entrants"].items() if "checkpoint" in entry}
    previous, retained = reusable_replays(output, plan)
    reused_games = 2 * len(retained) * sum(pair in previous for pair in pairs)
    jobs = match_jobs(output, pairs, openings, entries, previous, retained)
    pending = defaultdict(dict)
    shard_count = len(range(0, len(openings), SHARD_OPENINGS))

    def accept(pair, offset, match):
        if offset is not None:
            shards = pending[pair]
            shards[offset] = match
            if len(shards) != shard_count:
                return
            match = merge_shards(pair, openings, pending.pop(pair), output)
        record(match)

    if workers == 1:
        for pair, offset, args in jobs:
            accept(pair, offset, play_arena_shard(*args))
        return reused_games
    multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        futures = {pool.submit(play_arena_shard, *args): (pair, offset) for pair, offset, args in jobs}
        for job in as_completed(futures):
            accept(*futures[job], job.result())
    return reused_games


def run(course, number, workers, run_dir="phase3-selfplay"):
    torch.set_num_threads(1)
    output = course / "wall-defense" / "selfplay-full-arena" / f"round-{number:02d}"
    output.mkdir(parents=True, exist_ok=True)
    with (output.parent / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = output / "plan.json"
        previous_plan = read_json(frozen) if frozen.is_file() else None
        locked_round = previous_plan.get("reuse", {}).get("round", 0) if previous_plan is not None else None
        plan = json.loads(json.dumps(plan_for_round(course, number, locked_round, run_dir)))
        if previous_plan is not None and previous_plan != plan:
            raise ValueError("The frozen full Arena plan changed")
        engine_path = output / "engine.json"
        engine = engine_identity()
        if engine_path.is_file() and read_json(engine_path) != engine:
            raise ValueError("The frozen full Arena evaluation engine changed")
        atomic_json(engine_path, engine)
        atomic_json(frozen, plan)

        previous = read_json(course / "course.json")["wall_full_arena"]
        progress = {key: previous[key] for key in ("ratings", "models", "games") if key in previous}
        progress.update(status="running", selfplay_round=number, pairs=len(plan["new_pairs"]), completed_pairs=0,
                        published_pairs=previous.get("published_pairs", previous["pairs"]))
        publish(course, progress)
        matches = []

        def record(match):
            matches.append(match)
            progress["completed_pairs"] = len(matches)
            publish(course, progress)
            print(f"Full Arena round {number} {len(matches)}/{progress['pairs']} {' vs '.join(match['pair'])}", flush=True)

        done = output / "results.json"
        try:
            if done.is_file():
                sealed = read_json(done)
            else:
                reused_games = collect(output, plan, workers, record)
                expected = {frozenset(pair) for pair in plan["new_pairs"]}
                if len(matches) != len(expected) or {frozenset(m["pair"]) for m in matches} != expected:
                    raise ValueError("The full Arena has missing or duplicate matches")
                result = summarize(plan, matches, matches)
                if reused_games:
                    result["new_games"] -= reused_games
                    result["reused_games"] = reused_games
                for row in result["models"]:
                    if (round_number := plan["entrants"][row["name"]].get("selfplay_round")) is not None:
                        row["selfplay_round"] = round_number
                sealed = {**result, "selfplay_round": number, "independence": plan["independence"], "matches": matches}
                atomic_json(done, sealed)
            verify_additions(output, plan, sealed)
        except Exception as exc:
            publish(course, {**progress, "status": "failed", "error": str(exc)})
            raise
        publish(course, {key: value for key, value in sealed.items() if key != "matches"})
        print(f"Full Arena round {number} sealed: {sealed['pairs']} pairs, {sealed['games']} games", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", required=True, type=Path)
    parser.add_argument("--round", required=True, type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.round < 1:
        parser.error("round and workers must be positive")
    run(args.course.resolve(), args.round, args.workers)
