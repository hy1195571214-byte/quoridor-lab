"""Evaluate the frozen Phase 1, Phase 2 and selected AlphaZero entrants together."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import torch

from . import az_search
from .level1_arena import MAX_PLIES, estimate_elo
from .phase1_monitor import read_json
from .phase3_round import independent_holdout, position_group
from .phase3_selfplay import SIMULATIONS
from .route_wall_arena import verify_additions
from .selfplay_full_arena import collect, engine_identity
from .train_level1 import sha256
from .training_monitor import atomic_json

SELECTED_ROUNDS = {"mlp": (1400, 1450, 1650), "cnn32": (1500, 300, 1100)}
NETWORKS = {"mlp": "MLP", "cnn32": "CNN"}
RUN_DIR = "phase3-az-restart"
OPENING_SEED = 165_920_026
OPENING_COUNT = 100
GLOBAL_MODE = "global-256"
TOURNAMENT_NAME = "23 策略循环赛"
COURSE_KEY = "selected_full_arena"


def model_entry(source, arch, mode, label, **metadata):
    return {**{key: source[key] for key in ("checkpoint", "sha256", "update")},
            "arch": arch, "mode": mode, "label": label, **metadata}


def build_plan(course):
    phase1 = read_json(course / "final-arena/plan.json")["models"]
    phase2 = read_json(course / "phase2-mcts/plan.json")
    if 256 not in phase2["simulations"]:
        raise ValueError("The Phase 2 manifest is missing the fixed 256-simulation budget")
    entrants = {}
    for arch, network in NETWORKS.items():
        for level in range(1, 6):
            name = f"{arch}-level{level}"
            entrants[name] = model_entry(phase1[name], arch, "direct", f"{network} Level {level}", level=level)
        source = phase2["models"][arch]
        if source["sha256"] != phase1[f"{arch}-level5"]["sha256"]:
            raise ValueError(f"Phase 2 {network} is not using the qualified Level 5 weights")
        entrants[f"{arch}-mcts-256"] = model_entry(source, arch, GLOBAL_MODE, f"MCTS {network} Level 5",
                                                  level=5, simulations=256)

    arena = read_json(course / "arena.json")
    banks = [arena[key] for key in ("training_openings", "curriculum_openings", "final_openings")]
    banks.extend(arena["gate_openings"])
    for path in (course / RUN_DIR).glob("round-*/level-elo/plan.json"):
        banks.append(read_json(path)["openings"])
    for arch, rounds in SELECTED_ROUNDS.items():
        for number in rounds:
            folder = course / RUN_DIR / f"round-{number}"
            receipt = read_json(folder / "trained.json")
            source = receipt["candidates"][arch]
            if (receipt["round"], receipt["status"], source["update"], source["mode"]) != (
                    number, "trained", number, az_search.MODE):
                raise ValueError(f"{arch} round {number} is missing its completed candidate")
            name = f"{arch}-selfplay-round-{number}"
            entrants[name] = model_entry(source, arch, az_search.MODE, f"第 {number} 轮 {NETWORKS[arch]}",
                                         selfplay_round=number, simulations=SIMULATIONS)
            schedule = read_json(folder / "plan.json")
            banks.append(schedule["mlp_openings"] if arch == "mlp" else schedule["selfplay_openings"])

    for depth, difficulty in enumerate(("简单", "中等", "困难"), 1):
        name = f"level{depth}"
        entrants[name] = dict(arch="baseline", mode="search", label=f"搜索型 AI · {difficulty}",
                              search_depth=depth, algorithm="greedy" if depth == 1 else "minimax")
    entrants["bfs"] = dict(arch="baseline", mode="bfs", label="BFS 最短路径")
    entrants["random"] = dict(arch="baseline", mode="random", label="随机基线")

    openings = independent_holdout(OPENING_SEED, OPENING_COUNT, banks)
    if len({position_group(opening) for opening in openings}) != OPENING_COUNT:
        raise ValueError("Opening positions must be distinct up to reflection")
    costs = {GLOBAL_MODE: 4, az_search.MODE: 2, "search": 1}
    pairs = sorted(combinations(entrants, 2),
                   key=lambda pair: -sum(costs.get(entrants[name]["mode"], 0) for name in pair))
    return dict(protocol="selected-full-arena-v1", opening_seed=OPENING_SEED,
                openings=openings, games_per_pair=2 * OPENING_COUNT, max_plies=MAX_PLIES,
                entrants=entrants, new_pairs=pairs)


def summarize(plan, matches):
    expected = {tuple(pair) for pair in plan["new_pairs"]}
    by_pair = {tuple(match["pair"]): match for match in matches}
    if set(by_pair) != expected or len(matches) != len(expected):
        raise ValueError("Incomplete or duplicate Arena pairing")

    scores = {}
    records = {name: Counter() for name in plan["entrants"]}
    truncated = 0
    for pair in plan["new_pairs"]:
        left, right = pair
        match = by_pair[left, right]
        score = match["scores"]
        if score["games"] != plan["games_per_pair"] or score["illegal"]:
            raise ValueError(f"Invalid tournament result for {left} and {right}")
        scores[left, right] = score
        truncated += score["truncated"]
        for name, win, loss in ((left, "wins", "losses"), (right, "losses", "wins")):
            records[name].update(wins=score[win], losses=score[loss], games=score["games"],
                                 truncated=score["truncated"])
            records[name].update(match["defense"].get(name, {}))

    ratings = sorted(estimate_elo(scores).items(), key=lambda item: (-item[1], item[0]))
    models = []
    for name, elo in ratings:
        entry = plan["entrants"][name]
        public = {key: value for key, value in entry.items() if key != "checkpoint"}
        models.append(dict(public, name=name, elo=elo, **records[name]))
    return dict(status="completed", round=TOURNAMENT_NAME, completed_pairs=len(matches),
                pairs=len(matches), games=sum(s["games"] for s in scores.values()),
                games_per_pair=plan["games_per_pair"], new_truncated=truncated, new_illegal=0,
                ratings=ratings, models=models, matches=[by_pair[tuple(pair)] for pair in plan["new_pairs"]])


def publish(course, state):
    with (course / ".course.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_json(course / "course.json")
        data[COURSE_KEY] = state
        atomic_json(course / "course.json", data)


def run(course, output, workers):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_file = output / "plan.json"
        plan = read_json(plan_file)
        engine = engine_identity()
        if not plan:
            if read_json(course / RUN_DIR / "loop.json").get("status") != "paused":
                raise ValueError("The training loop must be paused before starting this tournament")
            plan = build_plan(course)
            plan["engine"] = engine
            atomic_json(plan_file, plan)
        if plan["engine"] != engine:
            raise ValueError("The frozen Arena engine changed")
        for name, entry in plan["entrants"].items():
            if "checkpoint" in entry and sha256(Path(entry["checkpoint"])) != entry["sha256"]:
                raise ValueError(f"The frozen checkpoint changed for {name}")

        matches = []
        total = len(plan["new_pairs"])
        progress = dict(status="running", round=TOURNAMENT_NAME, pairs=total, completed_pairs=0,
                        games_per_pair=plan["games_per_pair"])
        started = monotonic()

        def record(match):
            matches.append(match)
            progress["completed_pairs"] = len(matches)
            if len(matches) % 10 == 0 or len(matches) == total:
                publish(course, progress)
            print(f"{len(matches)}/{total} pairs, {monotonic() - started:.0f}s, {' vs '.join(match['pair'])}",
                  flush=True)

        publish(course, progress)
        print(f"Starting {total} pairs at {plan['games_per_pair']} games each using {workers} workers", flush=True)
        result_file = output / "results.json"
        try:
            result = read_json(result_file)
            if not result:
                collect(output, plan, workers, record)
                result = summarize(plan, matches)
                atomic_json(result_file, result)
            elif json.dumps(summarize(plan, result["matches"]), sort_keys=True) != json.dumps(result, sort_keys=True):
                raise ValueError("The saved Arena totals do not match the completed pairing scores")
            verify_additions(output, plan, result)
        except Exception as error:
            publish(course, {**progress, "status": "failed", "error": str(error)})
            raise
        publish(course, {key: value for key, value in result.items() if key != "matches"})
        print(f"Verified and published {result['games']} games in {result['pairs']} pairs", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--course", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.course.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
