"""Evaluate each iteration against frozen opponents on independent, seat-paired openings."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .fast_observation import fast_action_mask
from . import az_search
from .level1_arena import MAX_PLIES, bot_action, estimate_elo
from .mcts import (FrozenEvaluator, choose, choose_guarded_wall_mcts, choose_route_checked_global_mcts,
                   choose_route_checked_wall_mcts, position_key)
from .phase1_final_arena import ARENA_SEED, verify_match_replays
from .phase1_monitor import read_json
from .phase3_forced_goal import check_short_goal_tactics
from .phase3_pawn_progress import break_pawn_repetition, progress_checked_pawn
from .phase3_selfplay import SIMULATIONS, model_at
from .rules import State
from .train_level1 import sha256
from .training_monitor import atomic_json

ANCHORS = ("bfs", "level2", "level3")
MODES = ("direct", "global", "guarded")


def audit_defense(state, action, counters):
    """Use the rules engine to check every wall-only defense opportunity."""
    side = state.turn
    opponent = 3 - side
    their_goal = 0 if opponent == 1 else 8
    if not state.remaining[side - 1] or not any(
        row == their_goal for row, _ in state.legal_destinations(opponent)
    ):
        return
    escapes = []
    for option in np.flatnonzero(fast_action_mask(state)).tolist():
        child = state.apply(option)
        if child.winner or not any(row == their_goal for row, _ in child.legal_destinations()):
            if option < 81:
                return
            escapes.append(option)
    if escapes:
        counters["opportunities"] += 1
        counters["misses"] += action not in escapes


@lru_cache(maxsize=6)
def evaluator_for(arch, checkpoint, digest):
    torch.set_num_threads(1)
    model, _, balance = model_at(arch, checkpoint, digest)
    return FrozenEvaluator(model, balance, cache_size=8000)


@lru_cache(maxsize=100000)
def model_action(arch, checkpoint, digest, mode, position):
    pawns, walls, stock, turn, plies = position
    state = State(pawns, walls, stock, turn, None, ("",) * plies)
    net = evaluator_for(arch, checkpoint, digest)
    if mode in ("global", "global-256"):
        return choose(state, net, simulations=256 if mode == "global-256" else SIMULATIONS)[0]
    if mode in ("global-route", "global-route-pawn", "global-route-pawn-reserve", "global-route-tactic"):
        action = choose_route_checked_global_mcts(state, net, simulations=SIMULATIONS)[0]
        if mode == "global-route-tactic":
            return check_short_goal_tactics(state, action, net)
        return progress_checked_pawn(state, action, net) if mode != "global-route" else action
    if mode in ("guarded", "guarded-tactic"):
        action = choose_guarded_wall_mcts(state, net, simulations=SIMULATIONS)[0]
        return check_short_goal_tactics(state, action, net) if mode == "guarded-tactic" else action
    if mode in ("guarded-route", "guarded-route-pawn", "guarded-route-pawn-reserve", "guarded-route-tactic"):
        action = choose_route_checked_wall_mcts(state, net, simulations=SIMULATIONS)[0]
        if mode == "guarded-route-tactic":
            return check_short_goal_tactics(state, action, net)
        return progress_checked_pawn(state, action, net) if mode != "guarded-route" else action
    return net(state)[3]


def verify_rows(rows, openings, opponent, offset=0):
    if offset:
        rows = [{**row, "seed": row["seed"] - offset} for row in rows]
    return verify_match_replays(rows, openings, opponent)


def write_match(pair, openings, rows, totals, target, offset=0):
    scores = verify_rows(rows, openings, pair[1], offset)
    replay = target.with_suffix(".jsonl.gz")
    temp = replay.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    temp.replace(replay)
    result = dict(pair=pair, scores=scores, defense=totals, replay=str(replay))
    atomic_json(target, result)
    return result


def play_match(pair, openings, entries, dest, offset=0):
    left, right = pair
    target = dest / f"{left}--{right}.json"
    replay = target.with_suffix(".jsonl.gz")
    if target.is_file() and replay.is_file():
        result = read_json(target)
        with gzip.open(replay, "rt", encoding="utf-8") as stream:
            if result["scores"] == verify_rows([json.loads(line) for line in stream], openings, right, offset):
                return result
    participants = [name for name in pair if name in entries]
    totals = {name: Counter(opportunities=0, misses=0) for name in participants}
    rows = []
    for index, opening in enumerate(openings):
        start = State.from_moves(opening)
        seed = ARENA_SEED + offset + index
        for player in (1, 2):
            state = start
            track_history = any(entries[name][3] == az_search.MODE for name in participants)
            seen = az_search.opening_history(opening)[1] if track_history else None
            defense = {name: Counter(opportunities=0, misses=0) for name in participants}
            while not state.winner and len(state.history) < MAX_PLIES:
                name = left if state.turn == player else right
                if entry := entries.get(name):
                    if entry[3] == az_search.MODE:
                        action = az_search.decide(state, evaluator_for(*entry[:3]), seen)[0]
                    else:
                        action = model_action(*entry, position_key(state))
                    if entry[3] in ("guarded-route-pawn", "global-route-pawn"):
                        action = break_pawn_repetition(state, action, evaluator_for(*entry[:3]))
                    if entry[3] in ("guarded-route-pawn-reserve", "global-route-pawn-reserve"):
                        action = break_pawn_repetition(state, action, evaluator_for(*entry[:3]), save_walls=True)
                    audit_defense(state, action, defense[name])
                else:
                    action = bot_action(state, name, seed ^ 40391 if name == left else seed)
                state = state.apply(action)
                if seen is not None:
                    seen[az_search.board_key(state)] += 1
            outcome = "truncated" if not state.winner else "wins" if state.winner == player else "losses"
            rows.append(dict(opponent=right, seed=seed, learner_player=player, opening=opening,
                             moves=state.history, result=outcome, wall_defense=defense))
            for name in participants:
                totals[name].update(defense[name])
    return write_match(pair, openings, rows, totals, target, offset)


def merge_shards(pair, openings, shards, dest):
    rows = []
    totals = {}
    for _, result in sorted(shards.items()):
        with gzip.open(result["replay"], "rt", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream)
        for name, counts in result["defense"].items():
            totals.setdefault(name, Counter(opportunities=0, misses=0)).update(counts)
    return write_match(pair, openings, rows, totals, dest / ("--".join(pair) + ".json"))


def opening_groups(openings):
    from .phase3_round import position_group

    groups = {}
    for i, opening in enumerate(openings):
        groups.setdefault(position_group(opening), []).append(i)
    return list(groups.values())


def paired_intervals(matches, contrasts, n_openings, *, openings=None):
    pairs = [tuple(row["pair"]) for row in matches]
    outcomes = np.zeros((n_openings, len(pairs), 2), dtype=np.int32)
    for j, match in enumerate(matches):
        with gzip.open(match["replay"], "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["result"] in ("wins", "losses"):
                    outcomes[row["seed"] - ARENA_SEED, j, int(row["result"] == "losses")] += 1
        if outcomes[:, j].sum(0).tolist() != [match["scores"][k] for k in ("wins","losses")]:
            raise ValueError("Paired resampling has inconsistent game counts")
    groups = opening_groups(openings) if openings is not None else [[i] for i in range(n_openings)]
    outcomes = np.stack([outcomes[group].sum(axis=0) for group in groups])
    games = np.array([2 * len(group) for group in groups])
    rng = np.random.default_rng(195417)
    indices = rng.integers(len(groups), size=(1000, len(groups)))
    deltas = {pair: [] for pair in contrasts}
    win_rates = {pair: [] for pair in contrasts}
    duel_indices = {pair: pairs.index(pair) for pair in contrasts}
    for sample in indices:
        counts = outcomes[sample].sum(0)
        ratings = estimate_elo({p:dict(wins=int(w), losses=int(l)) for p, (w,l) in zip(pairs,counts,strict=True)})
        for left, right in contrasts:
            pair = left, right
            deltas[pair].append(ratings[left] - ratings[right])
            # The denominator includes paired openings at which a game may have been capped.
            win_rates[pair].append(counts[duel_indices[pair], 0] / games[sample].sum())
    percentile = lambda data: np.percentile(data, [2.5, 97.5]).tolist()
    return {p:dict(elo_delta_ci95=percentile(deltas[p]), win_rate_ci95=percentile(win_rates[p])) for p in contrasts}


def paired_win_rate(match, n_openings):
    """Bootstrap by starting position, keeping both seats and any transpositions together."""
    wins = np.zeros(n_openings, dtype=np.int32)
    openings = [None] * n_openings
    seats = set()
    with gzip.open(match["replay"], "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["seed"] - ARENA_SEED
            player = row["learner_player"]
            if not 0 <= index < n_openings or player not in (1, 2) or (index, player) in seats:
                raise ValueError("Invalid paired replay")
            opening = tuple(row["opening"])
            if openings[index] is not None and openings[index] != opening:
                raise ValueError("Paired replay changed the opening between seats")
            openings[index] = opening
            seats.add((index, player))
            wins[index] += row["result"] == "wins"
    if len(seats) != 2 * n_openings or wins.sum() != match["scores"]["wins"]:
        raise ValueError("Incomplete paired replay")
    groups = opening_groups(openings)
    wins = np.asarray([wins[group].sum() for group in groups])
    games = np.asarray([2 * len(group) for group in groups])
    rng = np.random.default_rng(195417)
    indices = rng.integers(len(groups), size=(1000, len(groups)))
    return np.percentile(wins[indices].sum(axis=1) / games[indices].sum(axis=1), [2.5, 97.5]).tolist()


def evaluate_round(course, output, plan, workers, context, state, publish):
    from .phase3_round import REPLAY_DISJOINT_FROM_ROUND, replay_holdout

    require_disjoint = state["round"] >= REPLAY_DISJOINT_FROM_ROUND
    dest = output / "evaluation"
    existing = read_json(dest / "plan.json")
    if require_disjoint and existing and "replay_independence" not in existing:
        dest = output / "evaluation-verified"
    dest.mkdir(exist_ok=True)
    entries = {}
    incumbents = []
    comparisons = []
    candidate_pairs = []
    same_mode = {}
    modes = plan.get("evaluation_modes", MODES)
    for arch, source in plan["models"].items():
        teacher = plan.get("training_sources", {}).get(arch, source)
        incumbent = f"{arch}-incumbent"
        incumbents.append(incumbent)
        entries[incumbent] = arch, source["checkpoint"], source["sha256"], source["mode"]
        checkpoint = output / f"{arch}-round{state['round']:02d}.pt"
        digest = sha256(checkpoint)
        for mode in modes:
            name = f"{arch}-az-{mode}"
            entries[name] = arch, str(checkpoint), digest, mode
            candidate_pairs += [(name, incumbent), (name,"level3")]
            comparisons.append((name, incumbent))
            if plan.get("teacher") == "guarded" and (source["mode"] != mode or teacher["sha256"] != source["sha256"]):
                reference = f"{arch}-source-{mode}"
                entries[reference] = arch, teacher["checkpoint"], teacher["sha256"], mode
                same_mode[name] = reference
                candidate_pairs.append((name, reference))
                candidate_pairs.append((reference, "level3"))
    anchors = [*combinations(ANCHORS,2), *((a,n) for a in ANCHORS for n in incumbents), tuple(incumbents)]
    pairs = candidate_pairs + anchors
    spec = dest / "plan.json"
    previous = read_json(spec)
    bank = plan["evaluation_openings"]
    manifest = dict(entries=entries, pairs=pairs, simulations=SIMULATIONS)
    if require_disjoint:
        bank, independence = replay_holdout(course, output, plan, state["round"], previous)
        manifest["replay_independence"] = independence
        state["replay_independence"] = independence
    manifest = json.loads(json.dumps({**manifest, "openings":bank}))
    if spec.exists() and previous != manifest:
        raise ValueError("Cannot reuse a Phase 3 evaluation with different weights or openings")
    atomic_json(spec, manifest)
    state.update(status="evaluating", evaluation=dict(done=0,total=len(pairs)))
    publish(course, state)

    matches = []
    openings = [tuple(o) for o in bank]
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = {}
        shards = {}
        pending = []
        for pair in pairs:
            target = dest / ("--".join(pair) + ".json")
            if target.is_file() and target.with_suffix(".jsonl.gz").is_file():
                futures[pool.submit(play_match, pair, openings, entries, dest)] = pair, None
            else:
                pending.append(pair)
        for pair in pending:
            heavy = "level3" in pair and any(name in entries and entries[name][3] == "global" for name in pair)
            # Small pools need replay checkpoints even when a duel is not usually expensive.
            if len(openings) <= 20 or (workers > 3 and not heavy):
                futures[pool.submit(play_match, pair, openings, entries, dest)] = pair, None
                continue
            shards[pair] = {}
            for first in range(0, len(openings), 20):
                folder = dest / "shards" / f"{first:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                game = pool.submit(play_match, pair, openings[first:first + 20], entries, folder, first)
                futures[game] = pair, first
        for future in as_completed(futures):
            result = future.result()
            pair, offset = futures[future]
            if offset is not None:
                shards[pair][offset] = result
                if len(shards[pair]) != len(range(0, len(openings), 20)):
                    continue
                result = merge_shards(pair, openings, shards[pair], dest)
            matches.append(result)
            state["evaluation"]["done"] = len(matches)
            publish(course, state)
            print("paired", len(matches), result["pair"], result["scores"], result["defense"], flush=True)
    by_pair = {tuple(row["pair"]):row for row in matches}
    ratings = estimate_elo({p:r["scores"] for p,r in by_pair.items()})
    intervals = paired_intervals(matches, comparisons, len(openings), openings=openings)
    results = {}
    for (name, incumbent), interval in intervals.items():
        arch, _, mode = name.split("-")
        duel = by_pair[name, incumbent]["scores"]
        stress = by_pair[name, "level3"]["scores"]
        tests = by_pair[name, incumbent], by_pair[name, "level3"]
        defense = Counter()
        for test in tests:
            defense.update(test["defense"][name])
        truncated = duel["truncated"] + stress["truncated"]
        illegal = duel["illegal"] + stress["illegal"]
        promoted = (interval["win_rate_ci95"][0] > .50 and defense["opportunities"] > 0
                    and defense["misses"] == truncated == illegal == 0)
        results.setdefault(arch,{})[mode] = dict(elo=float(ratings[name]), incumbent_elo=float(ratings[incumbent]),
                delta_elo=float(ratings[name]-ratings[incumbent]), **interval, **defense, truncated=truncated,
                illegal=illegal, incumbent_wins=duel["wins"], incumbent_losses=duel["losses"],
                incumbent_games=duel["games"], level3_wins=stress["wins"], stress_games=stress["games"],
                promoted=promoted)
        if name in same_mode:
            reference = same_mode[name]
            reference_result = by_pair[name, reference]
            reference_match = reference_result["scores"]
            results[arch][mode].update(source_same_mode_elo=ratings[reference],
                                       source_same_mode_wins=reference_match["wins"],
                                       source_same_mode_games=reference_match["games"],
                                       source_same_mode_truncated=reference_match["truncated"],
                                       source_same_mode_illegal=reference_match["illegal"],
                                       source_same_mode_misses=reference_result["defense"][name]["misses"])
    games = sum(row["scores"]["games"] for row in matches)
    state.update(status="evaluated", results=results, games=games)
    atomic_json(output / "results.json", {**state, "matches":matches, "ratings":ratings})
    publish(course, state)
    return results
