"""Measure frozen Phase 1 policies with and without MCTS on seat-swapped Arena openings."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import gzip
import json
import math
import multiprocessing
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .level1_arena import MAX_PLIES, bot_action, estimate_elo
from .mcts import FrozenEvaluator, choose, position_key
from .phase1_curriculum import Opponents
from .phase1_final_arena import ANCHORS, ARENA_SEED, load_frozen_arena, verify_match_replays
from .phase1_monitor import read_json
from .rules import State
from .training_monitor import atomic_json
from .train_level1 import sha256

ARCHS = ("mlp", "cnn32")
BUDGETS = (32, 64, 128, 256)
TIMED_MS = 10
DIRECT = "direct"
TIMED = "timed"


@contextmanager
def lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def specifications():
    fixed = [(arch, budget, other, DIRECT) for budget in BUDGETS for arch in ARCHS
             for other in sorted(ARCHS, key=lambda name: name != arch)]
    timed = [(arch, TIMED, arch, DIRECT) for arch in ARCHS]
    return fixed, [*timed, ("mlp", TIMED, "cnn32", TIMED)]


def stem(spec):
    arch, budget, other, other_budget = spec
    return f"{arch}-{budget}--{other}-{other_budget}"


def update_dashboard(course, results):
    fixed, _ = specifications()
    summary = {key: results[key] for key in ("status", "completed_matches", "total_matches", "checkpoints", "matched_ms")}
    summary["comparisons"] = []
    summary["latency"] = results["latency"]
    summary["full64_progress"] = read_json(course / "phase2-mcts/full64/progress.json")
    full = read_json(course / "phase2-mcts/full64/ratings.json")
    if full:
        summary["full64"] = {k:full[k] for k in ("ratings", "gains", "games")}
    for record in results["matches"].values():
        arch, budget, opponent, other_budget = record["spec"]
        if budget == TIMED and other_budget == TIMED:
            summary["time_duel"] = record["scores"]
        if arch == opponent:
            scores = record["scores"]
            summary["comparisons"].append(dict(arch=arch, budget=budget, wins=scores["wins"], games=scores["games"],
                                               truncated=scores["truncated"], delta=record["head_to_head_elo"],
                                               mean_ms=record.get("timing", {}).get("left", {}).get("mean_ms")))
    summary["comparisons"].sort(key=lambda row: (row["arch"], 10000 if row["budget"]==TIMED else row["budget"]))
    if all(stem(spec) in results["matches"] for spec in fixed):
        phase1 = read_json(course / "ARENA_RESULTS.json")
        matches = {tuple(r["players"]):r for r in phase1["matches"]}
        for spec in fixed:
            arch, budget, other, _ = spec
            matches[(f"{arch}-mcts-{budget}", f"{other}-level5")] = results["matches"][stem(spec)]["scores"]
        ratings = estimate_elo(matches)
        summary["elo"] = {name: float(value) for name,value in ratings.items() if name.endswith("-level5") or "-mcts-" in name}
        atomic_json(course / "phase2-mcts/elo.json", dict(ratings=ratings, pairs=len(matches),
                    games=sum(s["games"] for s in matches.values()), phase1_results_sha256=sha256(course / "ARENA_RESULTS.json")))
    with (course / ".course.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        state = read_json(course / "course.json")
        state["phase2"] = summary
        atomic_json(course / "course.json", state)


def load_models(models, cache_size):
    torch.set_num_threads(1)
    return {name: FrozenEvaluator(model, balance, cache_size=cache_size)
            for name, (model, balance) in Opponents(models).models.items()}


def paired_interval(rows):
    # Resample openings as clusters. The two seats always stay together.
    pairs = np.zeros((len(rows) // 2, 2), dtype=int)
    for r in rows:
        index = r["seed"] - ARENA_SEED
        if r["result"] in ("wins", "losses"):
            pairs[index, int(r["result"] == "losses")] += 1
    rng = np.random.default_rng(71432)
    samples = pairs[rng.integers(len(pairs), size=(4000, len(pairs)))].sum(1)
    elo = 400 * np.log10((samples[:, 0] + .5) / (samples[:, 1] + .5))
    return np.percentile(elo, [2.5, 97.5]).tolist()


def run_match(folder, spec, models, openings):
    target = folder / (stem(spec) + ".json")
    replay = target.with_suffix(".jsonl.gz")
    left, budget, right, right_budget = spec
    right_id = f"{right}-{right_budget}"
    if target.exists() and replay.exists():
        result = read_json(target)
        with gzip.open(replay, "rt", encoding="utf-8") as f:
            checked = verify_match_replays([json.loads(line) for line in f], openings, right_id)
        if result.get("scores") == checked:
            return result
    timed = budget == TIMED
    nets = load_models({name:models[name] for name in (left,right) if name in models}, 0 if timed else 16384)
    action_cache = {}
    timing = {"left": [], "right": []}
    simulations = {"left": [], "right": []}
    rows = []
    starts = [State.from_moves(o) for o in openings]
    for i, start in enumerate(starts):
        for player in (1, 2):
            state = start
            while not state.winner and len(state.history) < MAX_PLIES:
                learner = state.turn == player
                name, limit, side = (left, budget, "left") if learner else (right, right_budget, "right")
                key = name, limit, position_key(state)
                if name in ANCHORS:
                    # Phase 1 played these bots on the left, using this seed for their moves.
                    action = bot_action(state, name, (ARENA_SEED + i) ^ 40391)
                elif not timed and key in action_cache:
                    action = action_cache[key]
                else:
                    before = perf_counter_ns()
                    if limit == DIRECT:
                        action, used = nets[name](state)[3], 0
                    elif limit == TIMED:
                        action, used = choose(state, nets[name], time_ms=TIMED_MS)
                    else:
                        action, used = choose(state, nets[name], simulations=limit)
                    if timed:
                        timing[side].append((perf_counter_ns() - before) / 1e6)
                        simulations[side].append(used)
                    else:
                        action_cache[key] = action
                state = state.apply(action)
            outcome = "truncated" if state.winner is None else "wins" if state.winner == player else "losses"
            rows.append(dict(seed=ARENA_SEED+i, opening=openings[i], learner_player=player, opponent=right_id,
                             result=outcome, moves=state.history))
    scores = verify_match_replays(rows, openings, right_id)
    delta = 400 * math.log10((scores["wins"] + .5) / (scores["losses"] + .5))
    result = dict(spec=spec, scores=scores, head_to_head_elo=delta, elo_ci95=paired_interval(rows))
    if timed:
        result["timing"] = {side: dict(mean_ms=float(np.mean(values)), mean_simulations=float(np.mean(simulations[side])),
                                       p95_ms=float(np.percentile(values, 95))) for side,values in timing.items()}
    temporary = replay.with_suffix(".tmp")
    with gzip.open(temporary,"wt",encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row)+"\n")
    temporary.replace(replay)
    atomic_json(target,result)
    return result


def benchmark(course, models):
    # Same board positions and one CPU thread; no cross-decision policy or action cache.
    nets = load_models(models, 0)
    pairs = read_json(course / "final-arena/plan.json")["pairs"]
    direct_pair = next(pair for pair in pairs if set(pair) == {"mlp-level5", "cnn32-level5"})
    source = course / "final-arena" / ("--".join(direct_pair) + ".jsonl.gz")
    with gzip.open(source, "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    positions = []
    for i, row in enumerate(rows[::8]):
        moves = row["moves"]
        start = len(row["opening"])
        offset = (0, .5, .9)[i % 3]
        positions.append(State.from_moves(moves[:start+int((len(moves)-start-1)*offset)]))
    measured = {}
    for arch, net in nets.items():
        net(positions[0])
        measured[arch] = {}
        for budget in (DIRECT,*BUDGETS):
            ms = []
            for s in positions:
                before = perf_counter_ns()
                if budget == DIRECT:
                    net(s)
                else:
                    choose(s,net,simulations=budget)
                ms.append((perf_counter_ns()-before)/1e6)
            measured[arch][str(budget)] = dict(mean_ms=float(np.mean(ms)),median_ms=float(np.median(ms)),
                                                p95_ms=float(np.percentile(ms,95)),positions=len(ms))
    return measured


def full64(course, workers):
    """Extend the original 15-player round robin by two 64-simulation entrants."""
    folder = course / "phase2-mcts"
    dest = folder / "full64"
    dest.mkdir(exist_ok=True)
    with (folder/".writer.lock").open("a") as base_run, lock(dest/".writer.lock"):
        fcntl.flock(base_run, fcntl.LOCK_EX)
        if read_json(folder/"results.json").get("status") != "completed":
            raise ValueError("Complete the fixed-budget and timed comparison first")
        plan = read_json(folder/"plan.json")
        first = read_json(course/"ARENA_RESULTS.json")
        roster = read_json(course/"final-arena/plan.json")["models"]
        frozen,digest = load_frozen_arena(course)
        if first["arena_sha256"] != digest or plan["arena_sha256"] != digest:
            raise ValueError("Arena opening banks differ")
        if plan["source_sha256"] != sha256(Path(__file__).with_name("mcts.py")):
            raise ValueError("The search implementation changed since the fixed-budget experiment")
        for arch in ARCHS:
            if roster[arch+"-level5"]["sha256"] != plan["models"][arch]["sha256"]:
                raise ValueError("Qualified model differs from the Phase 1 roster")
        models = {**roster,**plan["models"]}
        opponents = [*ANCHORS, *(name for name in roster if not name.endswith("-level5"))]
        jobs = [(arch,64,name,DIRECT) for arch in ARCHS for name in opponents] + [("mlp",64,"cnn32",64)]
        manifest = dict(phase1_results_sha256=sha256(course/"ARENA_RESULTS.json"), phase2_plan_sha256=sha256(folder/"plan.json"),
                        opponents={n:m["sha256"] for n,m in roster.items()}, matches=[list(j) for j in jobs])
        if (dest/"plan.json").exists() and manifest != read_json(dest/"plan.json"):
            raise ValueError("The comparison roster changed")
        atomic_json(dest/"plan.json",manifest)
        matches = {tuple(r["players"]):r for r in first["matches"]}
        for arch in ARCHS:
            for other in ARCHS:
                pair = (arch+"-mcts-64",other+"-level5")
                matches[pair] = read_json(folder/(stem((arch,64,other,DIRECT))+".json"))["scores"]
        openings = [tuple(o) for o in frozen["final_openings"]]
        multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
        atomic_json(dest/"progress.json",dict(done=0,total=len(jobs)))
        measured = read_json(folder/"results.json")
        update_dashboard(course, measured)
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("forkserver")) as pool:
            futures = [pool.submit(run_match,dest,job,models,openings) for job in jobs]
            for n, future in enumerate(as_completed(futures),1):
                result = future.result()
                arch, budget, other, other_budget = result["spec"]
                pair = (arch+"-mcts-64",other+"-mcts-64" if other_budget==64 else other)
                matches[pair]=result["scores"]
                atomic_json(dest/"progress.json",dict(done=n,total=len(jobs)))
                update_dashboard(course, measured)
                print("full64",n,len(jobs),stem(result["spec"]),result["scores"]["wins"],flush=True)
        if len(matches)!=136 or any(s["games"]!=200 for s in matches.values()):
            raise ValueError("Incomplete 17-player round robin")
        ratings=estimate_elo(matches)
        atomic_json(dest/"ratings.json",dict(ratings=sorted(ratings.items(),key=lambda item:-item[1]),
                    gains={a:ratings[a+"-mcts-64"]-ratings[a+"-level5"] for a in ARCHS},
                    games=sum(s["games"] for s in matches.values()),
                    matches=[dict(**{k:v for k,v in r.items() if k!="players"},players=p) for p,r in matches.items()]))
        update_dashboard(course, read_json(folder/"results.json"))


def audit_full64(course):
    from .phase2_intervals import elo_intervals

    folder = course / "phase2-mcts"
    dest = folder / "full64"
    with lock(dest / ".writer.lock"):
        results = read_json(dest / "ratings.json")
        matches = {tuple(row["players"]): row for row in results["matches"]}
        replays = {}
        for a, b in matches:
            if a.endswith("-mcts-64"):
                name = a.removesuffix("-mcts-64")
                if b.endswith("-level5"):
                    base, spec = folder, (name, 64, b.removesuffix("-level5"), DIRECT)
                elif b.endswith("-mcts-64"):
                    base, spec = dest, (name, 64, b.removesuffix("-mcts-64"), 64)
                else:
                    base, spec = dest, (name, 64, b, DIRECT)
                path = base / (stem(spec) + ".jsonl.gz")
            else:
                path = course / "final-arena" / f"{a}--{b}.jsonl.gz"
            replays[a,b] = path
        results["gain_ci95"] = elo_intervals(matches, replays)
        atomic_json(dest / "ratings.json", results)
    update_dashboard(course, read_json(folder/"results.json"))


def main(course, workers):
    folder = course / "phase2-mcts"
    folder.mkdir(exist_ok=True)
    with lock(folder/".writer.lock"):
        arena,digest = load_frozen_arena(course)
        roster = read_json(course/"final-arena/plan.json")["models"]
        qualified = read_json(course/"course.json")["stages"][-1]["promotion"]
        models = {a:qualified[a]["qualified"] for a in ARCHS}
        for a,m in models.items():
            if m["sha256"] != roster[a+"-level5"]["sha256"] or sha256(Path(m["checkpoint"])) != m["sha256"]:
                raise ValueError("Final Arena and the frozen qualified checkpoint must agree")
        fixed,timed = specifications()
        plan = dict(protocol="phase2-puct-v1", models=models, arena_sha256=digest, openings=100, seats=2,
                    max_plies=MAX_PLIES, simulations=BUDGETS, matched_ms=TIMED_MS, exploration=1.5,
                    prior_temperature=2., device="cpu", threads_per_worker=1, root_noise=False,
                    source_sha256=sha256(Path(__file__).with_name("mcts.py")), matches=fixed+timed)
        plan_path=folder/"plan.json"
        if plan_path.exists() and read_json(plan_path)!=json.loads(json.dumps(plan)):
            raise ValueError("Phase 2 resume requires the same weights, search settings and opening bank")
        atomic_json(plan_path,plan)
        openings=[tuple(o) for o in arena["final_openings"]]
        results={}
        def publish(status):
            snapshot=dict(status=status,total_matches=len(fixed)+len(timed),completed_matches=len(results),
                        checkpoints={a:m["update"] for a,m in models.items()},matches=results,
                        latency=read_json(folder/"latency.json"),matched_ms=TIMED_MS)
            atomic_json(folder/"results.json",snapshot)
            update_dashboard(course,snapshot)
        publish("running")
        def record(result):
            ident=stem(result["spec"]);results[ident]=result;publish("running")
            print(ident,result["scores"]["wins"],result["scores"]["losses"],result["scores"]["truncated"],flush=True)
        multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("forkserver")) as pool:
            jobs=[pool.submit(run_match,folder,spec,models,openings) for spec in fixed]
            for job in as_completed(jobs):
                record(job.result())
        if not (folder/"latency.json").exists():
            atomic_json(folder/"latency.json",benchmark(course,models))
        for spec in timed:
            record(run_match(folder,spec,models,openings))
        publish("completed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--refresh-board",action="store_true",help="Publish saved comparison results on the course dashboard")
    parser.add_argument("--full-64",action="store_true",help="Extend the frozen Phase 1 round robin at 64 simulations per move")
    parser.add_argument("--audit-full-64",action="store_true",help="Verify paired replay counts and bootstrap Elo gains")
    args=parser.parse_args()
    if args.refresh_board:
        update_dashboard(args.course.resolve(),read_json(args.course/"phase2-mcts/results.json"))
    elif args.full_64:
        full64(args.course.resolve(),args.workers)
        audit_full64(args.course.resolve())
    elif args.audit_full_64:
        audit_full64(args.course.resolve())
    else:
        main(args.course.resolve(),args.workers)
