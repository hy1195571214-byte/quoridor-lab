"""Run successive guarded self-play generations with the selected evaluation cadence."""
import argparse
import fcntl
import os
from pathlib import Path
import time
import traceback

from . import phase3_round
from .phase3_evaluation import paired_win_rate
from .phase1_monitor import read_json
from .train_level1 import sha256
from .training_monitor import atomic_json


FULL_ARENA_INTERVAL = 1000


def save_status(course, progress_file, state):
    atomic_json(progress_file, state)
    with (course / ".course.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = read_json(course / "course.json")
        report["phase3_loop"] = {
            key: state[key] for key in ("round", "status", "last_completed", "latest_evaluation",
                                        "round_evaluation", "full_arena_interval", "benchmark_interval",
                                        "run_dir", "workers", "replay_storage", "error") if key in state
        }
        atomic_json(course / "course.json", report)


def round_results(course, output, state, workers):
    round_number = state["round"]
    report = output / "results.json"
    saved = read_json(report)
    if not saved or (round_number >= phase3_round.REPLAY_DISJOINT_FROM_ROUND
                     and "replay_independence" not in saved):
        trained = all(
            (output / f"{arch}-round{round_number:02d}.pt").is_file()
            and (output / f"{arch}-training.json").is_file()
            for arch in state["models"]
        )
        stage = "evaluate" if trained else "all"
        frozen = read_json(output / "plan.json")
        trainers = frozen.get("training_sources", {}) if frozen else state.get("training_sources", {})
        phase3_round.main(course, workers, stage, round_number, state["models"], training_sources=trainers)
    result = read_json(report)
    if result.get("round") != round_number or result.get("status") != "evaluated":
        raise ValueError(f"Phase 3 round {round_number} has no complete evaluation")
    return result


def checkpoint_entry(output, arch, round_number):
    checkpoint = output / f"{arch}-round{round_number:02d}.pt"
    return dict(checkpoint=str(checkpoint), sha256=sha256(checkpoint), mode="guarded", update=round_number)


def finish_training_round(course, output, state, workers):
    """Advance the training generation from saved self-play and fitted weights."""
    number = state["round"]
    frozen = read_json(output / "plan.json")
    trainers = frozen.get("training_sources", {}) if frozen else state.get("training_sources", {})
    if any(not (output / f"{arch}-round{number:02d}.pt").is_file()
           or not (output / f"{arch}-training.json").is_file() for arch in state["models"]):
        phase3_round.main(course, workers, "train", number, state["models"], training_sources=trainers,
                          reserve_evaluation=False)
        frozen = read_json(output / "plan.json")
    if frozen.get("teacher") != "guarded":
        raise ValueError("The training generation requires guarded self-play")
    candidates, training, advanced = {}, {}, {}
    for arch, model in frozen["models"].items():
        evidence = read_json(output / f"{arch}-training.json")
        parent = frozen.get("training_sources", {}).get(arch, model)
        outcomes = evidence["outcomes"]
        if evidence["source_sha256"] != parent["sha256"] or sum(outcomes.values()) != frozen["games_per_arch"]:
            raise ValueError(f"Round {number} self-play training evidence changed for {arch}")
        training[arch] = evidence
        candidates[arch] = checkpoint_entry(output, arch, number)
        if outcomes.get("natural") == frozen["games_per_arch"]:
            advanced[arch] = candidates[arch]
    manifest = dict(round=number, status="trained", games=sum(sum(row["outcomes"].values()) for row in training.values()),
                    candidates=candidates, advanced=list(advanced), training=training)
    atomic_json(output / "trained.json", manifest)
    current = read_json(course / "course.json").get("phase3", {})
    phase = current if current.get("round") == number else dict(round=number)
    phase.update(status="trained", training=training, round_evaluation="milestone")
    phase.pop("evaluation", None)
    phase3_round.publish(course, phase)
    if state.get("last_completed", {}).get("results"):
        state["latest_evaluation"] = state["last_completed"]
    state.setdefault("training_sources", {}).update(advanced)
    state["last_completed"] = {key: manifest[key] for key in ("round", "status", "games", "advanced")}
    state["round"] += 1
    return advanced


def advance_guarded_sources(state, result, output, archs):
    """Advance training in the required search mode while keeping the release comparison."""
    if result.get("status") != "evaluated":
        return {}
    reference_plan = read_json(output / "plan.json")
    matches = {tuple(match["pair"]): match for match in result["matches"]}
    teachers = state.setdefault("training_sources", {})
    advanced = {}
    for arch in archs:
        release = state["models"][arch]
        if reference_plan["models"][arch] != release:
            continue
        teacher = teachers.get(arch, release)
        if reference_plan.get("training_sources", {}).get(arch, release) != teacher:
            continue
        row = result["results"][arch]["guarded"]
        candidate = f"{arch}-az-guarded"
        other = f"{arch}-source-guarded"
        match = matches.get((candidate, other))
        against_level3 = matches.get((other, "level3"))
        if match is None or against_level3 is None:
            continue
        if any(row.get(key) != 0 for key in ("misses", "truncated", "illegal",
                                             "source_same_mode_misses", "source_same_mode_truncated",
                                             "source_same_mode_illegal")):
            continue
        if (not match["defense"][candidate]["opportunities"]
                or row["level3_wins"] < against_level3["scores"]["wins"]):
            continue
        openings = result.get("replay_independence", {}).get("distinct_openings", len(reference_plan["evaluation_openings"]))
        ci95 = paired_win_rate(match, openings)
        if ci95[0] > .50:
            teachers[arch] = checkpoint_entry(output, arch, result["round"])
            advanced[arch] = dict(round=result["round"], wins=match["scores"]["wins"],
                                  games=match["scores"]["games"], win_rate_ci95=ci95)
    return advanced


def advance(state, result, output):
    promoted = []
    for arch in state["models"]:
        row = result["results"][arch]["guarded"]
        if not row["promoted"] or any(row.get(f"source_same_mode_{key}", 0)
                                      for key in ("misses", "truncated", "illegal")):
            continue
        state["models"][arch] = checkpoint_entry(output, arch, state["round"])
        state.get("training_sources", {}).pop(arch, None)
        promoted.append(arch)
    guarded = advance_guarded_sources(state, result, output, state["models"].keys() - set(promoted))
    state["last_completed"] = {
        **{key: result[key] for key in ("round", "games", "results")},
        "promoted": promoted,
        "guarded_training_advances": guarded,
    }
    state["round"] += 1
    return promoted


def run(course, workers, seed_guarded_round=None, skip_round_evaluation=False):
    root = course / "phase3-selfplay"
    with (root / ".loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress_file = root / "loop.json"
        state = read_json(progress_file)
        if not state:
            first = read_json(root / "round-02" / "plan.json")
            state = dict(round=2, models=first["models"])
        if skip_round_evaluation:
            state["round_evaluation"] = "milestone"
            state["full_arena_interval"] = FULL_ARENA_INTERVAL
        if seed_guarded_round is not None:
            if seed_guarded_round >= state["round"]:
                raise ValueError("The training source round must already be complete")
            previous = root / f"round-{seed_guarded_round:02d}"
            guarded = advance_guarded_sources(state, read_json(previous / "results.json"),
                                              previous, state["models"])
            print("Advanced guarded training sources from prior round", guarded or "none", flush=True)
        failures = 0
        while True:
            state.update(status="running", pid=os.getpid())
            state.pop("error", None)
            save_status(course, progress_file, state)
            number = state["round"]
            output = root / f"round-{number:02d}"
            print(f"Starting guarded self-play round {number}", flush=True)
            try:
                if state.get("round_evaluation") == "milestone":
                    advanced = finish_training_round(course, output, state, workers)
                else:
                    result = round_results(course, output, state, workers)
                    advanced = advance(state, result, output)
            except Exception as exc:
                failures += 1
                state.update(status="retrying" if failures < 3 else "failed", error=str(exc))
                save_status(course, progress_file, state)
                traceback.print_exc()
                if failures >= 3:
                    raise
                time.sleep(20)
                continue
            failures = 0
            save_status(course, progress_file, state)
            print(f"Completed round {number}. Advanced: {', '.join(advanced) or 'none'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--seed-guarded-round", type=int)
    parser.add_argument("--skip-round-evaluation", action="store_true")
    args = parser.parse_args()
    run(args.course.resolve(), args.workers, args.seed_guarded_round, args.skip_round_evaluation)
