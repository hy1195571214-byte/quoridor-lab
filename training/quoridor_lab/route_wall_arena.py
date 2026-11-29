"""Add the validated wall-check strategy to the existing verified Arena."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
from itertools import combinations
import json
import multiprocessing
from pathlib import Path

from .level1_arena import estimate_elo
from .phase1_final_arena import verify_match_replays
from .phase1_monitor import read_json
from .phase3_evaluation import merge_shards, paired_intervals, play_match
from .train_level1 import sha256
from .training_monitor import atomic_json


CANDIDATE = "mlp-wall-route"
REFERENCE = "mlp-wall-guarded"
ROUTES = {
    "mlp": dict(candidate=CANDIDATE, reference=REFERENCE, proof="mlp-route-checked",
                base="full-arena", output="route-checked-full-arena", mode="guarded-route"),
    "cnn": dict(candidate="cnn32-wall-global-route", reference="cnn32-wall-global", proof="cnn-global-route-checked",
                base="route-checked-full-arena", output="cnn-route-checked-full-arena", mode="global-route"),
}


def publish(course, summary):
    with (course / ".course.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_json(course / "course.json")
        data["wall_full_arena"] = summary
        atomic_json(course / "course.json", data)


def inputs(course, kind="mlp"):
    config = ROUTES[kind]
    old = course / "wall-defense" / config["base"]
    proof = course / "phase3-selfplay/experiments" / config["proof"]
    qualification = read_json(proof / "results.json")
    if not qualification.get("identified_improvement"):
        raise ValueError("The wall check must qualify independently before entering the full Arena")
    prior = read_json(old / "results.json")
    verified = read_json(old / "verified.json")
    arena = read_json(old / "plan.json")
    entrants = dict(arena["entrants"])
    paired = {frozenset(x["pair"]) for x in prior["matches"]}
    if (len(paired) != len(prior["matches"]) or verified["games"] != prior["games"]
            or paired != {frozenset(pair) for pair in combinations(entrants, 2)}):
        raise ValueError("The inherited verified Arena is incomplete")
    if "results_sha256" in verified and verified["results_sha256"] != sha256(old / "results.json"):
        raise ValueError("The already verified Arena results changed")
    tested = read_json(proof / "plan.json")["entries"]["calibrated"]
    source = entrants[config["reference"]]
    if tested != [source["arch"], source["checkpoint"], source["sha256"], config["mode"]]:
        raise ValueError("The test and the Arena do not use the same checkpoint")
    for entry in entrants.values():
        if "checkpoint" in entry and sha256(Path(entry["checkpoint"])) != entry["sha256"]:
            raise ValueError("An Arena entrant's checkpoint changed")
    candidate = config["candidate"]
    additions = [(candidate, name) for name in entrants]
    entrants[candidate] = {**source, "mode": config["mode"]}
    manifest = dict(openings=arena["openings"], entrants=entrants,
                    audited=[*arena["audited"], candidate], new_pairs=additions,
                    inherited_sha256=sha256(old / "results.json"),
                    verification_sha256=sha256(old / "verified.json"),
                    qualification_sha256=sha256(proof / "results.json"))
    return manifest, prior


def summarize(plan, matches, fresh):
    scores = {tuple(match["pair"]): match["scores"] for match in matches}
    if len(scores) != len(matches):
        raise ValueError("An Arena pairing was counted twice")
    ratings = estimate_elo(scores)
    standings = sorted(ratings.items(), key=lambda item: (-item[1], item[0]))
    ranks = {name: i for i, (name, _) in enumerate(standings, 1)}
    models = []
    for name in plan["audited"]:
        counts = Counter(opportunities=0, misses=0)
        record = Counter()
        for result in matches:
            if name not in result["pair"]:
                continue
            row = result["scores"]
            first = name == result["pair"][0]
            record["wins"] += row["wins" if first else "losses"]
            record["losses"] += row["losses" if first else "wins"]
            record.update({key: row[key] for key in ("games", "truncated", "illegal")})
            counts.update(result["defense"][name])
        entry = plan["entrants"][name]
        models.append(dict(name=name, arch=entry["arch"], mode=entry["mode"], rank=ranks[name],
                           elo=float(ratings[name]), **record, **counts))
    return dict(status="completed", ratings=standings, models=models, pairs=len(matches),
                completed_pairs=len(matches), games=sum(s["games"] for s in scores.values()),
                new_pairs=len(fresh), new_games=sum(r["scores"]["games"] for r in fresh),
                new_truncated=sum(r["scores"]["truncated"] for r in fresh),
                new_illegal=sum(r["scores"]["illegal"] for r in fresh))


def verify_additions(output, plan, result):
    """Seal the new replays against the inherited opening and seat schedule."""
    openings = [tuple(o) for o in plan["openings"]]
    expected = {tuple(pair) for pair in plan["new_pairs"]}
    matches = {tuple(match["pair"]): match for match in result["matches"]}
    for pair in expected:
        match = matches[pair]
        with gzip.open(match["replay"], "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if verify_match_replays(rows, openings, pair[1]) != match["scores"]:
            raise ValueError(f"Replayed scores changed for {pair}")
        for name, saved in match["defense"].items():
            total = Counter()
            for row in rows:
                total.update(row["wall_defense"][name])
            if total != Counter(saved):
                raise ValueError(f"Replayed defense counts changed for {pair}")
    atomic_json(output / "verified.json",
                dict(games=result["games"], results_sha256=sha256(output / "results.json")))


def run(course, workers, kind="mlp"):
    config = ROUTES[kind]
    candidate = config["candidate"]
    reference = config["reference"]
    output = course / "wall-defense" / config["output"]
    output.mkdir(exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, prior = inputs(course, kind)
        plan = json.loads(json.dumps(plan))
        spec = output / "plan.json"
        if spec.is_file() and read_json(spec) != plan:
            raise ValueError("The expanded Arena's frozen plan changed")
        atomic_json(spec, plan)
        done = output / "results.json"
        if done.is_file():
            result = read_json(done)
            verify_additions(output, plan, result)
            publish(course, {k: v for k, v in result.items() if k != "matches"})
            return
        openings = [tuple(o) for o in plan["openings"]]
        pairs = [tuple(p) for p in plan["new_pairs"]]
        entries = {name: (e["arch"], e["checkpoint"], e["sha256"], e["mode"])
                   for name, e in plan["entrants"].items() if "checkpoint" in e}
        progress = {k: v for k, v in prior.items() if k != "matches"}
        progress.update(status="running", pairs=len(prior["matches"]) + len(pairs),
                        completed_pairs=len(prior["matches"]), new_pairs=len(pairs), new_completed=0,
                        candidate=candidate)
        publish(course, progress)
        multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
        context = multiprocessing.get_context("forkserver")
        fresh = []
        partial = {}
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = {}
            for pair in pairs:
                opponent = plan["entrants"][pair[1]]
                target = output / ("--".join(pair) + ".json")
                heavy = (kind == "cnn" or pair[1] in ("level2", "level3")
                         or opponent["mode"] in ("global", "global-route"))
                if not heavy or target.is_file() or workers < 2:
                    futures[pool.submit(play_match, pair, openings, entries, output)] = pair, None
                    continue
                partial[pair] = {}
                for offset in range(0, len(openings), 20):
                    dest = output / "shards" / f"{offset:03d}"
                    dest.mkdir(parents=True, exist_ok=True)
                    job = pool.submit(play_match, pair, openings[offset:offset + 20], entries, dest, offset)
                    futures[job] = pair, offset
            for job in as_completed(futures):
                result = job.result()
                pair, offset = futures[job]
                if offset is not None:
                    partial[pair][offset] = result
                    if len(partial[pair]) != len(range(0, len(openings), 20)):
                        continue
                    result = merge_shards(pair, openings, partial[pair], output)
                fresh.append(result)
                progress.update(completed_pairs=len(prior["matches"]) + len(fresh), new_completed=len(fresh))
                publish(course, progress)
                print(f"Arena {len(fresh)}/{len(pairs)} {pair}: {result['scores']}", flush=True)
        all_matches = [*prior["matches"], *fresh]
        result = summarize(plan, all_matches, fresh)
        result["route_vs_reference"] = paired_intervals(all_matches, [(candidate, reference)], len(openings),
                                                       openings=openings)[candidate, reference]
        sealed = {**result, "matches": all_matches}
        atomic_json(done, sealed)
        verify_additions(output, plan, sealed)
        publish(course, result)
        print("Full Arena sealed", result["models"], result["route_vs_reference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--candidate", choices=tuple(ROUTES), default="mlp")
    args = parser.parse_args()
    course = args.course.resolve()
    try:
        run(course, args.workers, args.candidate)
    except BlockingIOError:
        raise
    except Exception as exc:
        with (course / ".course.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = read_json(course / "course.json")
            active = data.get("wall_full_arena", {})
            if active.get("status") == "running" and active.get("candidate") == ROUTES[args.candidate]["candidate"]:
                active.update(status="failed", error=str(exc))
                atomic_json(course / "course.json", data)
        raise
