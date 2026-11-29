"""Run and record a paired AlphaZero-style training round."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import gzip
import json
import multiprocessing
from pathlib import Path
import random

import torch

from .dataset_import import reflection_group
from .fast_observation import fast_action_mask
from .level1_arena import SearchPosition
from .mcts import route_checked_wall
from .phase1_monitor import read_json
from .phase3_pawn_progress import break_pawn_repetition
from .phase3_selfplay import (
    BATCH_SIZE, EPOCHS, EXPLORATION_PLIES, LEARNING_RATE, SIMULATIONS, fit, guarded_decision, play, replay_dir, selfplay_net,
)
from .rules import Action, State
from .search_demonstrations import make_opening, opening_pool
from .train_level1 import repeats_pawn_moves, sha256
from .training_monitor import atomic_json

ARCHS = {"mlp": "mlp", "cnn32": "cnn"}
GAMES = 200
HOLDOUT_OPENINGS = 100
REPLAY_DISJOINT_FROM_ROUND = 25
SHALLOW_OPENINGS_FROM_ROUND = 29
MLP_PAWN_COMPARISONS_FROM_ROUND = 36


def publish(course, state):
    with (course / ".course.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        existing = read_json(course / "course.json")
        existing["phase3"] = state
        atomic_json(course / "course.json", existing)


def original_models(course):
    service = read_json(course.parent / "local-models.json")["models"]
    models = {}
    for arch, slot in ARCHS.items():
        entry = service[slot]
        path = (course.parent / entry["checkpoint"]).resolve()
        if sha256(path) != entry["sha256"] or entry["update"] != {"mlp":37, "cnn32":14}[arch]:
            raise ValueError("A frozen Phase 3 source does not match its approved checkpoint")
        models[arch] = {**entry, "checkpoint": str(path)}
    return models


def position_group(opening):
    return _opening_position_group(tuple(opening))


@lru_cache(maxsize=65_536)
def _opening_position_group(opening):
    return position_group_for_state(State.from_moves(opening))


def position_group_for_state(state):
    return canonical_position(state.turn, state.pawns, state.walls)


def canonical_position(turn, pawns, walls):
    mirror_pawns = tuple((row, 8 - col) for row, col in pawns)
    mirror_walls = tuple(sorted((kind, row, 7 - col) for kind, row, col in walls))
    return turn, min((pawns, walls), (mirror_pawns, mirror_walls))


def path_blocking_wall(state, actions, rng, *, prefer_largest=True):
    """Pick a wall that extends the other route without extending our own."""
    player = state.turn
    opponent = 3 - player
    own = state.distance(player)
    other = state.distance(opponent)
    effective = []
    for action in actions:
        after = state.apply(action)
        added = after.distance(opponent) - other
        if added > 0 and after.distance(player) == own:
            effective.append((added, action))
    if not effective:
        return None
    if not prefer_largest:
        return rng.choice([action for _, action in effective])
    gain = max(added for added, _ in effective)
    return rng.choice([action for added, action in effective if added == gain])


def route_opening(seed, plies):
    """Start both pawns on route, then sample diverse non-repeating legal positions."""
    rng = random.Random(seed)
    state = State()
    seen = {(state.pawns, state.turn)}
    for ply in range(plies):
        children = [state.apply(Action("move", r, c)) for r, c in sorted(state.legal_destinations())]
        # Keep scripted starts out of immediate goal races, including jumps.
        options = [s for s in children if not s.winner and (s.pawns, s.turn) not in seen
                   and all(not any(r == goal for r, _ in s.legal_destinations(side))
                           for side, goal in ((1, 0), (2, 8)))]
        if not options:
            return None
        distances = [s.distance(state.turn) for s in options]
        best = min(distances)
        if ply < 2:
            state = rng.choice([s for s, d in zip(options, distances) if d == best])
        else:
            state = rng.choices(options, weights=[3 if d == best else 1 for d in distances])[0]
        seen.add((state.pawns, state.turn))
    return state.history


def independent_holdout(seed, count, banks, *, require_walls=False, effective_walls=False,
                        excluded_positions=(), wall_count=None, wider_wall_starts=False, route_guidance=False):
    """Build a holdout of distinct positions through mirrored and transposed histories."""
    schedule = ((1, count * 2 // 3), (2, count)) if require_walls else (
        (0, count // 4), (1, count * 3 // 4), (2, count))
    if wall_count is not None:
        schedule = ((wall_count, count),)
    elif require_walls and wider_wall_starts:
        schedule = (*schedule, (3, count))
    wall_counts = {walls for walls, _ in schedule}
    known = {tuple(opening) for bank in banks for opening in bank}
    if wider_wall_starts:
        # Different wall counts cannot produce the same board.
        known = {opening for opening in known if sum(len(move) == 3 for move in opening) in wall_counts}
    occupied = {position_group(opening) for opening in known}
    occupied.update(excluded_positions)
    rng = random.Random(seed)
    starts = []
    for walls, target in schedule:
        for attempt in range(8000 if wider_wall_starts else 4000):
            if len(starts) >= target:
                break
            if walls and wider_wall_starts:
                depths = range(6, 28, 2) if attempt < 4000 else range(28, 46, 2)
            else:
                depths = (6, 8, 10, 12) if walls else (8, 10, 12, 14, 16)
            plies = rng.choice(depths)
            prefix = (route_opening if route_guidance else make_opening)(rng.randrange(1 << 40), plies)
            if prefix is None:
                continue
            state = State.from_moves(prefix)
            for _ in range(walls):
                rr, cc = state.pawns[2 - state.turn]
                mask = fast_action_mask(state)
                actions = [Action.from_id(a) for a in range(81, 209) if mask[a]]
                near = [a for a in actions if abs(a.row - rr) + abs(a.col - cc) <= 3]
                if effective_walls:
                    chosen = (path_blocking_wall(state, near, rng, prefer_largest=not wider_wall_starts)
                              or path_blocking_wall(state, actions, rng, prefer_largest=not wider_wall_starts))
                    if chosen is None:
                        break
                else:
                    chosen = rng.choice(near or actions)
                state = state.apply(chosen)
            if len(state.walls) != walls:
                continue
            if any(row == goal for side, goal in ((1, 0), (2, 8))
                   for row, _ in state.legal_destinations(side)):
                continue
            key = position_group_for_state(state)
            if key not in occupied:
                occupied.add(key)
                starts.append(state.history)
    if len(starts) != count:
        if wider_wall_starts:
            raise ValueError(f"Generated only {len(starts)}/{count} distinct training wall openings")
        raise ValueError("Not enough independent evaluation positions")
    return starts


def replay_positions(output, plan):
    trained = set()
    for arch in plan["models"]:
        folder = replay_dir(output) / f"{arch}-games"
        for index in range(plan["games_per_arch"]):
            with gzip.open(folder / f"game-{index:03d}.json.gz", "rt", encoding="utf-8") as stream:
                replay = json.load(stream)
            state = State()
            trained.add(position_group_for_state(state))
            for move in replay["moves"]:
                state = state.apply(move)
                trained.add(position_group_for_state(state))
    return trained


def replay_holdout(course, output, plan, number, previous):
    """Check the bank against actual positions reached in both training replays."""
    trained = replay_positions(output, plan)
    proposed = plan["evaluation_openings"]
    count = len(proposed) or HOLDOUT_OPENINGS
    overlap = len({position_group(o) for o in proposed} & trained)
    if previous:
        openings = previous["openings"]
    elif overlap or not proposed:
        banks = [proposed]
        for i in range(1, number + 1):
            folder = output.parent / f"round-{i:02d}"
            earlier = read_json(folder / "plan.json")
            banks.extend(earlier.get(key, []) for key in
                         ("evaluation_openings", "selfplay_openings", "mlp_openings"))
            for subfolder in ("evaluation", "evaluation-verified"):
                verified = read_json(folder / subfolder / "plan.json")
                banks.append(verified.get("openings", []))
        for experiment in (output.parent / "experiments").glob("*/plan.json"):
            banks.append(read_json(experiment)["openings"])
        arena = read_json(course / "arena.json")
        banks.extend([*arena.get("gate_openings", []), arena.get("final_openings", []),
                      arena.get("training_openings", []), arena.get("curriculum_openings", [])])
        wall = read_json(course / "wall-defense/plan.json")
        banks.extend([wall.get("evaluation_openings", []), wall.get("practice_openings", [])])
        tournament = read_json(course / "wall-defense/full-arena/plan.json")
        banks.append(tournament.get("openings", []))
        openings = independent_holdout(45179164 + number * 100_000, count, banks,
                                       excluded_positions=trained)
    else:
        openings = proposed

    groups = {position_group(o) for o in openings}
    if len(groups) != count or groups & trained:
        raise ValueError("Phase 3 evaluation shares positions with self-play training")
    audit = dict(distinct_openings=len(groups), training_positions=len(trained),
                 planned_overlap=overlap, actual_overlap=0)
    return openings, audit


def pawn_alternative(state, wall):
    """Choose a shortest legal pawn continuation that leaves no immediate goal."""
    player = state.turn
    other_goal = 8 if player == 1 else 0
    after_wall = state.apply(wall)

    def exposes_goal(child):
        return any(row == other_goal for row, _ in child.legal_destinations())

    if (exposes_goal(after_wall)
            or after_wall.distance(3 - player) - state.distance(3 - player) > 2):
        return None
    candidates = []
    for row, col in state.legal_destinations():
        move = Action("move", row, col)
        child = state.apply(move)
        if not child.winner and not exposes_goal(child):
            candidates.append((child.distance(player), abs(4 - col), move.id))
    return min(candidates)[2] if candidates else None


def shorter_pawn_alternative(state, played):
    """Find a safe forward alternative to a pawn detour for paired self-play."""
    player = state.turn
    goal = 8 * (player - 1)
    opponent_goal = 8 - goal
    destinations = state.legal_destinations()
    if any(row == goal for row, _ in destinations):
        return None
    selected = state.apply(played)
    before = state.distance(player)
    selected_distance = selected.distance(player)
    if selected_distance < before or any(row == opponent_goal for row, _ in selected.legal_destinations()):
        return None

    candidates = []
    for row, col in destinations:
        move = Action("move", row, col)
        child = state.apply(move)
        distance = child.distance(player)
        if distance < before and distance <= selected_distance - 2 and not any(
            r == opponent_goal for r, _ in child.legal_destinations()
        ):
            candidates.append((distance, move.id))
    return min(candidates)[1] if candidates else None


def stronger_wall(state, played):
    opponent = 3 - state.turn
    goal = 0 if opponent == 1 else 8
    if any(row == goal for row, _ in state.legal_destinations(opponent)):
        return None
    reference = state.apply(played)
    if any(row == goal for row, _ in reference.legal_destinations()):
        return None
    position = SearchPosition(state.pawns, state.walls, state.remaining, state.turn)
    legal = fast_action_mask(state)
    walls = [Action.from_id(a) for a in range(81, 209) if legal[a] and a != played]
    own = reference.distance(state.turn)
    other = reference.distance(opponent)
    for wall in position.rank_legal_walls(walls, 12):
        child = state.apply(wall)
        if (child.distance(state.turn) <= own and child.distance(opponent) > other
                and not any(row == goal for row, _ in child.legal_destinations())):
            return wall.id
    return None


def pawn_cycle_alternative(state, played, evaluate):
    """Compare a repeated pawn move with a legal exit that keeps the remaining wall."""
    player = state.turn
    if not state.remaining[player - 1] or state.remaining[2 - player]:
        return None
    alternative = break_pawn_repetition(state, played, evaluate, save_walls=True)
    return alternative if alternative < 81 and alternative != played else None


def diverse_starts(previous, seed, known, holdout, *, branch_pairs=False, wall_or_pawn=False,
                   early_openings=None, compare_wall_quality=False, guide_wall_checks=False,
                   shallow_exclusions=None, pawn_choice_pairs=0, cycle_evaluate=None, route_net=None):
    occupied = {position_group(opening) for opening in holdout}
    histories = set(known)

    def take(candidates, count, excluded=()):
        selected = []
        for opening in candidates:
            if opening is None:
                continue
            history = reflection_group(opening)
            if history in histories:
                continue
            position = position_group(opening)
            if position in occupied or position in excluded:
                continue
            histories.add(history)
            occupied.add(position)
            selected.append(opening)
            if len(selected) == count:
                break
        return selected

    if early_openings is None:
        early = take((make_opening(seed + index, 8) for index in range(16_000)), 40 if branch_pairs else 80)
    else:
        early = take(early_openings, len(early_openings))
        if len(early) != len(early_openings):
            raise ValueError("Mixed-wall training openings must remain distinct")
    shallow = []
    opening_fn = route_opening if route_net is not None else make_opening
    if shallow_exclusions is not None:
        depths = 8 if route_net is not None else 3
        candidates = (opening_fn(seed + 85_000 + index, 4 + 2 * (index % depths))
                      for index in range(16_000))
        shallow = take(candidates, 36, shallow_exclusions)
        if len(shallow) < 36:
            wider_depths = 8 if route_net is not None else 2
            wider = (opening_fn(seed + 120_000 + index, 10 + 2 * (index % wider_depths))
                     for index in range(16_000))
            shallow.extend(take(wider, 36 - len(shallow), shallow_exclusions))
        if len(shallow) != 36:
            raise ValueError("Not enough distinct shallow self-play positions")
    rng = random.Random(seed + 20_000)
    architecture = "mlp" if wall_or_pawn else "cnn32" if compare_wall_quality else "*"
    replays = sorted(replay_dir(previous).glob(f"{architecture}-games/game-*.json.gz"))
    rng.shuffle(replays)
    middlegames = []
    comparisons = []
    wall_quality = []
    route_checks = []
    pawn_comparisons = []
    pawn_cycles = []
    played_exits = []
    for replay in replays:
        with gzip.open(replay, "rt", encoding="utf-8") as stream:
            game = json.load(stream)
        if not game["winner"]:
            continue
        moves = game["moves"]
        if route_net is not None:
            for ply, record in enumerate(game["visits"], len(game["opening"])):
                if "cycle_alternative_to" in record:
                    original = record["cycle_alternative_to"]
                    played_exits.append((tuple(moves[:ply]), [original, Action.parse(moves[ply]).id]))
        starts = [tuple(moves[:ply]) for ply in (14, 18, 22) if len(moves) > ply]
        middlegames.extend(o for o in starts if sum(len(move) == 3 for move in o) >= 2)
        if wall_or_pawn or compare_wall_quality:
            for ply in range(max(8, len(game["opening"])), min(44 if guide_wall_checks else 28, len(moves))):
                if len(moves[ply]) == 3:
                    sample = (tuple(moves[:ply]), Action.parse(moves[ply]).id)
                    if guide_wall_checks:
                        route_checks.append(sample)
                    if wall_or_pawn and ply < 28:
                        comparisons.append(sample)
                    if compare_wall_quality and ply < 28:
                        wall_quality.append(sample)
        if branch_pairs and not wall_or_pawn:
            for ply, visit in enumerate(game["visits"], len(game["opening"])):
                counts = sorted(visit["counts"], key=lambda row: (-row[1], row[0]))
                if 8 <= ply <= 36 and len(counts) >= 2 and counts[1][1] >= 2:
                    comparisons.append((tuple(moves[:ply]), counts))
        if pawn_choice_pairs:
            for ply in range(max(8, len(game["opening"])), min(44, len(moves))):
                move = Action.parse(moves[ply])
                if move.kind == "move":
                    pawn_comparisons.append((tuple(moves[:ply]), move.id))
        if cycle_evaluate is not None:
            for ply in range(max(8, len(game["opening"])), len(moves)):
                player = 1 + ply % 2
                recent = moves[max(0, ply - 15):ply + 1]
                if game.get("learner_player", player) == player and repeats_pawn_moves(recent):
                    pawn_cycles.append((tuple(moves[:ply]), Action.parse(moves[ply]).id))
    branches = []
    roots = set()
    if route_net is not None:
        # These two anchor positions deliberately recur in order to teach both seats.
        for state in (State(), State().apply("e2")):
            chosen, _ = guarded_decision(state, route_net)
            forward = Action.parse("e2" if state.turn == 1 else "e8").id
            if chosen != forward:
                kind = "wall_or_pawn" if chosen >= 81 else "pawn_choice"
                branches.append(([state.apply(a).history for a in (chosen, forward)], {kind: [chosen, forward]}))
                roots.add(position_group_for_state(state))
    opening_pairs = len(branches)

    def select_branches(pool, kind, limit, *, route_only=False, avoid_cycle=False):
        if len(branches) >= limit:
            return
        rng.shuffle(pool)
        for root, choices in pool:
            state = State.from_moves(root)
            root_key = position_group_for_state(state)
            if root_key in roots or root_key in occupied:
                continue
            if kind == "wall_or_pawn":
                alternate = pawn_alternative(state, Action.from_id(choices))
            elif kind == "wall_quality":
                alternate = route_checked_wall(state, choices) if route_only else stronger_wall(state, choices)
            elif kind == "cycle_exit":
                choices, alternate = choices
            elif kind == "pawn_choice":
                alternate = (pawn_cycle_alternative(state, choices, cycle_evaluate) if avoid_cycle
                             else shorter_pawn_alternative(state, choices))
            if kind:
                if alternate is None or alternate == choices:
                    continue
                choice_ids = [choices, alternate]
                labels = {"pawn_choice" if kind == "cycle_exit" else kind: choice_ids}
            else:
                choice_ids = [action for action, _ in choices[:2]]
                labels = choices
            actions = [Action.from_id(action) for action in choice_ids]
            children = [state.apply(action) for action in actions]
            if any(child.winner for child in children):
                continue
            openings = [child.history for child in children]
            keys = {position_group_for_state(child) for child in children}
            hashes = {reflection_group(opening) for opening in openings}
            if len(keys) != 2 or keys & occupied or hashes & histories:
                continue
            occupied.update(keys)
            histories.update(hashes)
            roots.add(root_key)
            branches.append((openings, labels))
            if len(branches) == limit:
                break
    checked_pairs = 0
    cycle_pairs = 0
    if branch_pairs:
        if compare_wall_quality:
            if guide_wall_checks:
                select_branches(route_checks, "wall_quality", opening_pairs + 20, route_only=True)
                checked_pairs = len(branches) - opening_pairs
            select_branches(wall_quality, "wall_quality", opening_pairs + 20)
        before = len(branches)
        if route_net is not None:
            select_branches(played_exits, "cycle_exit", before + 4)
        replayed_exits = len(branches) - before
        if pawn_choice_pairs:
            if cycle_evaluate is not None:
                select_branches(pawn_cycles, "pawn_choice", min(40, before + min(4, pawn_choice_pairs)),
                                avoid_cycle=True)
                cycle_pairs = len(branches) - before
            select_branches(pawn_comparisons, "pawn_choice", min(40, before + pawn_choice_pairs))
        select_branches(comparisons, "wall_or_pawn" if wall_or_pawn else None, 40)
    rng.shuffle(middlegames)
    drawn = take(middlegames, 160 - len(early) - 2 * len(branches))
    remaining = 160 - len(early) - len(drawn) - 2 * len(branches)
    extra = take((opening_fn(seed + 40_000 + index, 14) for index in range(16_000)), remaining) if remaining else []
    if len(extra) != remaining:
        raise ValueError("Not enough distinct training positions for the round")
    empty_count = 40 - len(shallow)
    starts = [()] * empty_count + shallow + early + drawn + extra
    evidence = dict(empty=empty_count, early=len(early), replay=len(drawn), extra=len(extra))
    if route_net is not None:
        evidence["standard_opening_pairs"] = opening_pairs
        evidence["replayed_cycle_exits"] = replayed_exits
    if shallow:
        evidence["shallow"] = len(shallow)
    pairs = {}
    for openings, counts in branches:
        pairs[str(len(starts))] = counts
        starts.extend(openings)
    if branch_pairs:
        evidence["branch_games"] = 2 * len(branches)
    if compare_wall_quality:
        evidence["wall_quality_pairs"] = sum(isinstance(labels, dict) and "wall_quality" in labels
                                             for _, labels in branches)
    if guide_wall_checks:
        evidence["route_guided_pairs"] = checked_pairs
    if pawn_choice_pairs:
        evidence["pawn_choice_pairs"] = sum(isinstance(labels, dict) and "pawn_choice" in labels
                                             for _, labels in branches)
    if cycle_evaluate is not None:
        evidence["pawn_cycle_pairs"] = cycle_pairs
    return starts, evidence, pairs


def earlier_weights(course, round_number, arch, source, incumbent, *, retain_archive=False):
    """Select recent guarded snapshots that stayed competitive and passed the safety checks."""
    root = course / "phase3-selfplay"
    seen = {source["sha256"]}
    pool = []
    if incumbent["sha256"] not in seen:
        pool.append(incumbent)
        seen.add(incumbent["sha256"])
    candidates = []
    numbers = range(max(2, round_number - 8), round_number)
    if retain_archive:
        archived = [int(path.parent.name.removeprefix("round-")) for path in root.glob("round-*/results.json")
                    if path.parent.name.removeprefix("round-").isdigit()]
        numbers = sorted(number for number in archived if 2 <= number < round_number)[-8:]
    for number in numbers:
        folder = root / f"round-{number:02d}"
        report = read_json(folder / "results.json")
        row = report.get("results", {}).get(arch, {}).get("guarded", {})
        if not row or any(row.get(key) != 0 for key in ("truncated", "misses", "illegal")):
            continue
        wins = row.get("source_same_mode_wins", row["incumbent_wins"])
        games = row.get("source_same_mode_games", row["incumbent_games"])
        if games and wins / games >= .40:
            candidates.append((wins / games, number, folder / f"{arch}-round{number:02d}.pt"))
    for _, _, path in sorted(candidates, reverse=True):
        if len(pool) == 3:
            break
        if not path.is_file():
            continue
        digest = sha256(path)
        if digest not in seen:
            pool.append(dict(checkpoint=str(path), sha256=digest))
            seen.add(digest)
    return pool


def pair_opponents(course, round_number, seed, models, sources, schedules, branches, *, retain_archive=False):
    planned = {}
    for arch, incumbent in models.items():
        pool = earlier_weights(course, round_number, arch, sources.get(arch, incumbent), incumbent,
                               retain_archive=retain_archive)
        games = {}
        if pool:
            rng = random.Random(seed + (1 if arch == "mlp" else 2))
            slots = sorted(map(int, branches[arch]))
            rng.shuffle(slots)
            for i, index in enumerate(slots[:len(slots) // 2]):
                entry = pool[i % len(pool)]
                learner = State.from_moves(schedules[arch][index][:-1]).turn
                for game in (index, index + 1):
                    games[str(game)] = dict(checkpoint=entry["checkpoint"], sha256=entry["sha256"],
                                            learner_player=learner)
        planned[arch] = games
    return planned


def make_plan(course, round_number=1, models=None, *, opening_layout=None, preserve_direct_policy=None,
              training_sources=None, mlp_wall_or_pawn=None, distinct_evaluation_positions=None,
              mixed_wall_starts=None, excluded_experiments=None, use_earlier_weights=None,
              effective_wall_starts=None, compare_wall_quality=None, mlp_route_guidance_sha256=None,
              replay_disjoint_evaluation=None, fresh_shallow_openings=None, mlp_pawn_comparisons=None,
              reserve_evaluation=True, retain_archive=None, mlp_pawn_cycles=None, wider_mixed_wall_starts=None,
              route_guidance=None):
    models = original_models(course) if models is None else models
    training_sources = training_sources or {}
    if training_sources.keys() - models.keys():
        raise ValueError("Unknown self-play architecture")
    for entry in (*models.values(), *training_sources.values()):
        if sha256(Path(entry["checkpoint"])) != entry["sha256"]:
            raise ValueError("A Phase 3 source checkpoint changed")
    arena = read_json(course / "arena.json")
    wall_plan = read_json(course / "wall-defense/plan.json")
    revision = read_json(course / "wall-defense/wall-mcts-guarded/plan.json")
    if replay_disjoint_evaluation is None:
        replay_disjoint_evaluation = round_number >= REPLAY_DISJOINT_FROM_ROUND
    if fresh_shallow_openings is None:
        fresh_shallow_openings = round_number >= SHALLOW_OPENINGS_FROM_ROUND
    if retain_archive is None:
        retain_archive = not reserve_evaluation
    if mlp_pawn_comparisons is None:
        mlp_pawn_comparisons = round_number >= MLP_PAWN_COMPARISONS_FROM_ROUND
    if mlp_pawn_cycles is None:
        mlp_pawn_cycles = not reserve_evaluation and mlp_pawn_comparisons
    if wider_mixed_wall_starts is None:
        wider_mixed_wall_starts = not reserve_evaluation
    if route_guidance is None:
        route_guidance = not reserve_evaluation and round_number >= MLP_PAWN_COMPARISONS_FROM_ROUND
    known_banks = [*arena["gate_openings"], arena["final_openings"], arena["training_openings"],
                   arena["curriculum_openings"], wall_plan.get("evaluation_openings", []),
                   wall_plan.get("practice_openings", []), revision.get("openings", [])]
    recent_training = []
    for previous_round in range(1, round_number):
        earlier = course / "phase3-selfplay" / f"round-{previous_round:02d}"
        previous = read_json(earlier / "plan.json")
        if not previous:
            raise ValueError(f"Missing Phase 3 round {previous_round}")
        if round_number == 2 and previous["models"] != models:
            raise ValueError("The teacher comparison requires the same original checkpoints")
        known_banks.extend((previous["selfplay_openings"], previous["evaluation_openings"]))
        if "mlp_openings" in previous:
            known_banks.append(previous["mlp_openings"])
        if fresh_shallow_openings and round_number - previous_round <= 3:
            recent_training.extend((previous["selfplay_openings"], previous.get("mlp_openings", [])))
        if replay_disjoint_evaluation:
            for subfolder in ("evaluation", "evaluation-verified"):
                sealed = read_json(earlier / subfolder / "plan.json")
                if "replay_independence" in sealed:
                    known_banks.append(sealed["openings"])
    seed_offset = (round_number - 1) * 100_000
    if opening_layout is None:
        opening_layout = "branched" if round_number >= 8 else "diverse" if round_number >= 4 else "paired"
    if preserve_direct_policy is None:
        preserve_direct_policy = round_number >= 6
    if mlp_wall_or_pawn is None:
        mlp_wall_or_pawn = round_number >= 12
    if distinct_evaluation_positions is None:
        distinct_evaluation_positions = round_number >= 14
    if mixed_wall_starts is None:
        mixed_wall_starts = round_number >= 15
    if use_earlier_weights is None:
        use_earlier_weights = round_number >= 16
    if effective_wall_starts is None:
        effective_wall_starts = round_number >= 17
    if compare_wall_quality is None:
        compare_wall_quality = round_number >= 18
    qualification = course / "phase3-selfplay/experiments/mlp-route-checked"
    if mlp_route_guidance_sha256 is None:
        mlp_route_guidance_sha256 = ""
        if round_number >= 19 and read_json(qualification / "results.json").get("identified_improvement"):
            tested = read_json(qualification / "plan.json")["entries"]["calibrated"][2]
            teacher = training_sources.get("mlp", models["mlp"])
            if teacher["sha256"] == tested:
                mlp_route_guidance_sha256 = sha256(qualification / "results.json")
    if mlp_route_guidance_sha256 and sha256(qualification / "results.json") != mlp_route_guidance_sha256:
        raise ValueError("The independent MLP wall-check qualification changed")
    if mixed_wall_starts:
        experiment_root = course / "phase3-selfplay" / "experiments"
        if excluded_experiments is None:
            excluded_experiments = {p.parent.name: sha256(p) for p in sorted(experiment_root.glob("*/plan.json"))}
        for name, digest in excluded_experiments.items():
            path = experiment_root / name / "plan.json"
            if sha256(path) != digest:
                raise ValueError("An excluded experiment changed its evaluation positions")
            known_banks.append(read_json(path)["openings"])
    known = {reflection_group(o) for bank in known_banks for o in bank}
    shallow_exclusions = ({position_group(o) for o in {tuple(o) for bank in recent_training for o in bank}
                           if (route_guidance or len(o) <= 12) and all(len(move) == 2 for move in o)}
                          if fresh_shallow_openings else None)
    route_nets = {}
    if route_guidance:
        for arch, entry in (models | training_sources).items():
            route_nets[arch] = selfplay_net(arch, entry["checkpoint"], entry["sha256"])
    early_openings = None
    evaluation = []
    if opening_layout in ("diverse", "branched"):
        if reserve_evaluation:
            holdout_seed = 61932000 + seed_offset
            evaluation = (independent_holdout(holdout_seed, HOLDOUT_OPENINGS, known_banks)
                          if distinct_evaluation_positions else opening_pool(holdout_seed, HOLDOUT_OPENINGS, 10, known))
        if mixed_wall_starts:
            early_openings = independent_holdout(75963000 + seed_offset, 40, [*known_banks, evaluation],
                                                 require_walls=True, effective_walls=effective_wall_starts,
                                                 wider_wall_starts=wider_mixed_wall_starts, route_guidance=route_guidance)
        previous = course / "phase3-selfplay" / f"round-{round_number - 1:02d}"
        starts, opening_counts, pairs = diverse_starts(previous, 74296000 + seed_offset, known, evaluation,
                                                     branch_pairs=opening_layout == "branched",
                                                     early_openings=early_openings,
                                                     compare_wall_quality=compare_wall_quality,
                                                     shallow_exclusions=shallow_exclusions,
                                                     route_net=route_nets.get("cnn32"))
    else:
        pairs = [()] * 20 + opening_pool(74296000 + seed_offset, 80, 8, known)
        known.update(reflection_group(o) for o in pairs)
        if reserve_evaluation:
            evaluation = opening_pool(61932000 + seed_offset, HOLDOUT_OPENINGS, 10, known)
        starts = [o for start in pairs for o in (start, start)]
    plan = dict(protocol="phase3-selfplay-v1", models=models,
                selfplay_openings=starts,
                evaluation_openings=evaluation, games_per_arch=GAMES, simulations=SIMULATIONS,
                exploration_plies=EXPLORATION_PLIES, root_noise_fraction=.25, root_noise_concentration=10.,
                epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                max_plies=256, exclude_truncated=True)
    if not reserve_evaluation:
        plan["reserve_evaluation"] = False
    if route_guidance:
        plan["route_guidance"] = True
    if round_number >= 2:
        plan.update(protocol="phase3-selfplay-guarded-v1", teacher="guarded", evaluation_modes=["guarded"])
    if round_number >= 3:
        plan.update(conservative=True, learning_rate=LEARNING_RATE * .25,
                    value_weight=.25, deduplicate_trajectories=True)
    if opening_layout in ("diverse", "branched"):
        plan.update(opening_layout=opening_layout, training_opening_counts=opening_counts)
    if opening_layout == "branched":
        plan["branch_pairs"] = pairs
    if preserve_direct_policy:
        plan["preserve_direct_policy"] = True
    if mlp_wall_or_pawn:
        previous = course / "phase3-selfplay" / f"round-{round_number - 1:02d}"
        cycle_evaluate = None
        if mlp_pawn_cycles:
            teacher = training_sources.get("mlp", models["mlp"])
            cycle_evaluate = selfplay_net("mlp", teacher["checkpoint"], teacher["sha256"])
        mlp_starts, mlp_counts, mlp_pairs = diverse_starts(previous, 76296000 + seed_offset, known, evaluation,
                                                          branch_pairs=True, wall_or_pawn=True,
                                                          early_openings=early_openings,
                                                          compare_wall_quality=compare_wall_quality,
                                                          guide_wall_checks=bool(mlp_route_guidance_sha256),
                                                          shallow_exclusions=shallow_exclusions,
                                                          pawn_choice_pairs=10 if mlp_pawn_comparisons else 0,
                                                          cycle_evaluate=cycle_evaluate, route_net=route_nets.get("mlp"))
        plan.update(mlp_openings=mlp_starts, mlp_opening_counts=mlp_counts, mlp_branch_pairs=mlp_pairs)
        if mlp_pawn_comparisons:
            plan["mlp_pawn_comparisons"] = True
        if mlp_pawn_cycles:
            plan["mlp_pawn_cycles"] = True
    if distinct_evaluation_positions:
        plan["distinct_evaluation_positions"] = True
    if replay_disjoint_evaluation:
        plan["replay_disjoint_evaluation"] = True
    if fresh_shallow_openings:
        plan["fresh_shallow_openings"] = True
    if mixed_wall_starts:
        plan.update(mixed_wall_starts=True, excluded_experiments=excluded_experiments)
        if wider_mixed_wall_starts:
            plan["wider_mixed_wall_starts"] = True
    if effective_wall_starts:
        plan["effective_wall_starts"] = True
    if compare_wall_quality:
        plan["compare_wall_quality"] = True
    if mlp_route_guidance_sha256:
        plan["mlp_route_guidance_sha256"] = mlp_route_guidance_sha256
    if training_sources:
        plan["training_sources"] = training_sources
    if use_earlier_weights:
        schedules = {"mlp": plan.get("mlp_openings", starts), "cnn32": starts}
        branches = {"mlp": plan.get("mlp_branch_pairs", plan.get("branch_pairs", {})),
                    "cnn32": plan.get("branch_pairs", {})}
        plan["training_opponents"] = pair_opponents(course, round_number, 73741000 + seed_offset, models,
                                                   training_sources, schedules, branches, retain_archive=retain_archive)
        if retain_archive:
            plan["retain_archive_opponents"] = True
    return plan


def collect_games(course, output, plan, context, workers, state, *, worker_threads=None):
    game_dir = replay_dir(output)
    journals = {}
    counts = {a:Counter() for a in ARCHS}
    for arch in ARCHS:
        journals[arch] = game_dir / f"{arch}-games"
        journals[arch].mkdir(exist_ok=True)
    schedules = {"mlp": plan.get("mlp_openings", plan["selfplay_openings"]), "cnn32": plan["selfplay_openings"]}
    pairs = {"mlp": plan.get("mlp_branch_pairs", plan.get("branch_pairs", {})),
             "cnn32": plan.get("branch_pairs", {})}
    seeds = {arch: {index + offset: index for index in map(int, matches) for offset in (0, 1)}
             for arch, matches in pairs.items()}
    initializer = torch.set_num_threads if worker_threads is not None else None
    initargs = (worker_threads,) if initializer else ()
    with ProcessPoolExecutor(workers, mp_context=context, initializer=initializer, initargs=initargs) as pool:
        futures = {}
        # Keep both architectures progressing from the start.
        for index in range(GAMES):
            for arch, model in (plan["models"] | plan.get("training_sources", {})).items():
                job = pool.submit(play, arch, model["checkpoint"], model["sha256"], index,
                                  tuple(schedules[arch][index]), journals[arch], plan.get("teacher", "global"),
                                  seeds[arch].get(index), plan.get("training_opponents", {}).get(arch, {}).get(str(index)),
                                  route_guidance=plan.get("route_guidance", False),
                                  seed_offset=plan.get("seed_offset", 0))
                futures[job] = arch
        for job in as_completed(futures):
            arch = futures[job]
            winner, plies = job.result()
            total = counts[arch]
            total["games"] += 1
            total["natural" if winner else "truncated"] += 1
            total["plies"] += plies
            if total["games"] % 10 == 0:
                state["selfplay"] = counts
                publish(course, state)
                print("self-play", arch, dict(total), flush=True)
    return journals


def main(course, workers, stage, round_number=1, models=None, *, training_sources=None, reserve_evaluation=True):
    torch.set_num_threads(1)
    output = course / "phase3-selfplay" / f"round-{round_number:02d}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = output / "plan.json"
        previous_plan = read_json(frozen) if frozen.exists() else None
        opening_layout = previous_plan.get("opening_layout", "paired") if previous_plan else None
        preserve_direct_policy = previous_plan.get("preserve_direct_policy", False) if previous_plan else None
        mlp_wall_or_pawn = "mlp_openings" in previous_plan if previous_plan else None
        distinct_evaluation_positions = previous_plan.get("distinct_evaluation_positions", False) if previous_plan else None
        mixed_wall_starts = previous_plan.get("mixed_wall_starts", False) if previous_plan else None
        wider_mixed_wall_starts = previous_plan.get("wider_mixed_wall_starts", False) if previous_plan else None
        excluded_experiments = previous_plan.get("excluded_experiments") if previous_plan else None
        use_earlier_weights = "training_opponents" in previous_plan if previous_plan else None
        effective_wall_starts = previous_plan.get("effective_wall_starts", False) if previous_plan else None
        compare_wall_quality = previous_plan.get("compare_wall_quality", False) if previous_plan else None
        mlp_route_guidance_sha256 = previous_plan.get("mlp_route_guidance_sha256", "") if previous_plan else None
        replay_disjoint_evaluation = previous_plan.get("replay_disjoint_evaluation", False) if previous_plan else None
        fresh_shallow_openings = previous_plan.get("fresh_shallow_openings", False) if previous_plan else None
        mlp_pawn_comparisons = previous_plan.get("mlp_pawn_comparisons", False) if previous_plan else None
        mlp_pawn_cycles = previous_plan.get("mlp_pawn_cycles", False) if previous_plan else None
        retain_archive = previous_plan.get("retain_archive_opponents", False) if previous_plan else None
        if previous_plan:
            reserve_evaluation = previous_plan.get("reserve_evaluation", True)
        plan = json.loads(json.dumps(make_plan(course, round_number, models, opening_layout=opening_layout,
                                              preserve_direct_policy=preserve_direct_policy,
                                              training_sources=training_sources, mlp_wall_or_pawn=mlp_wall_or_pawn,
                                              distinct_evaluation_positions=distinct_evaluation_positions,
                                              mixed_wall_starts=mixed_wall_starts,
                                              wider_mixed_wall_starts=wider_mixed_wall_starts,
                                              route_guidance=previous_plan.get("route_guidance", False) if previous_plan else None,
                                              excluded_experiments=excluded_experiments,
                                              use_earlier_weights=use_earlier_weights,
                                              effective_wall_starts=effective_wall_starts,
                                              compare_wall_quality=compare_wall_quality,
                                              mlp_route_guidance_sha256=mlp_route_guidance_sha256,
                                              replay_disjoint_evaluation=replay_disjoint_evaluation,
                                              fresh_shallow_openings=fresh_shallow_openings,
                                              mlp_pawn_comparisons=mlp_pawn_comparisons,
                                              reserve_evaluation=reserve_evaluation,
                                              retain_archive=retain_archive,
                                              mlp_pawn_cycles=mlp_pawn_cycles)))
        if previous_plan is not None and previous_plan != plan:
            raise ValueError("Phase 3 resume requires the same protocol and source weights")
        atomic_json(frozen, plan)
        multiprocessing.set_forkserver_preload(["quoridor_lab.phase1_final_arena"])
        context = multiprocessing.get_context("forkserver")
        teacher = plan.get("teacher", "global")
        state = dict(round=round_number, status="selfplay", games_per_arch=GAMES,
                     simulations=SIMULATIONS, teacher=teacher)
        if stage != "evaluate":
            publish(course, state)
            journals = collect_games(course, output, plan, context, workers, state)
            state.update(status="training", training={})
            publish(course, state)
            for arch, model in (plan["models"] | plan.get("training_sources", {})).items():
                candidate = output / f"{arch}-round{round_number:02d}.pt"
                evidence_file = output / f"{arch}-training.json"
                if candidate.is_file() and evidence_file.is_file():
                    evidence = read_json(evidence_file)
                else:
                    device = "cuda" if arch == "cnn32" and torch.cuda.is_available() else "cpu"
                    pairs = plan.get("mlp_branch_pairs", plan.get("branch_pairs")) if arch == "mlp" else plan.get("branch_pairs")
                    evidence = fit(arch, model["checkpoint"], model["sha256"], journals[arch], GAMES,
                                   candidate, device, teacher=teacher, conservative=plan.get("conservative", False),
                                   preserve_direct_policy=plan.get("preserve_direct_policy", False),
                                   branch_pairs=pairs,
                                   opponents=plan.get("training_opponents", {}).get(arch))
                    atomic_json(evidence_file, evidence)
                state["training"][arch] = evidence
                publish(course, state)
                print("trained", arch, evidence, flush=True)
            state["status"] = "trained"
            publish(course, state)
        if stage != "train":
            from .phase3_evaluation import evaluate_round
            previous = read_json(course / "course.json").get("phase3", {})
            if previous.get("round") == round_number:
                state["selfplay"] = previous.get("selfplay", {})
            state["training"] = {a:read_json(output / f"{a}-training.json") for a in ARCHS}
            results = evaluate_round(course, output, plan, workers, context, state, publish)
            print("evaluation", results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--stage", choices=("all","train","evaluate"), default="all")
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    if args.round < 1:
        parser.error("--round must be positive")
    main(args.course.resolve(), args.workers, args.stage, args.round)
