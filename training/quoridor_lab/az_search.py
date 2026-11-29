"""History-aware root exploration for the AlphaZero restart."""
from collections import Counter

import numpy as np

from .goal_defense import eligible_actions
from .level1_arena import SearchPosition
from .mcts import search_root
from .rules import Action, State


MODE = "az-repetition"


def board_key(state):
    return state.pawns, state.walls, state.remaining, state.turn


def opening_history(moves):
    state = State()
    seen = Counter([board_key(state)])
    for move in moves:
        state = state.apply(move)
        seen[board_key(state)] += 1
    return state, seen


def root_candidates(state, net, seen):
    actions, priors, _, direct = net(state)
    forced = eligible_actions(state, actions)
    best_first = sorted(zip(actions.tolist(), priors.tolist()), key=lambda row: -row[1])
    if forced is not None:
        safe = set(forced.tolist())
        candidates = [a for a, _ in best_first if a in safe]
    else:
        position = SearchPosition(state.pawns, state.walls, state.remaining, state.turn)
        pawns = [a for a in actions.tolist() if a < 81]
        walls = [Action.from_id(a) for a in actions.tolist() if a >= 81]
        candidates = [direct, *pawns]
        theirs = position.distance(3 - state.turn)
        effective = 0
        for wall in position.rank_legal_walls(walls, len(walls)):
            if position.apply(wall).distance(3 - state.turn) > theirs:
                candidates.append(wall.id)
                effective += 1
                if effective == 4:
                    break
        candidates = list(dict.fromkeys(candidates))
        # Moving either pawn can create an immediate winning jump for the opponent.
        goal = 8 if state.turn == 1 else 0
        if abs(state.pawns[2 - state.turn][0] - goal) <= 2:
            safe = [a for a in candidates if not any(
                r == goal for r, _ in state.apply(a).legal_destinations())]
            candidates = safe or candidates
    repeated = {a for a in candidates if a < 81 and seen[board_key(state.apply(a))] >= 2}
    fresh = [a for a in candidates if a not in repeated]
    if repeated and not fresh and forced is None:
        # A previously unlisted legal wall also leads to a new board.
        goal = 8 if state.turn == 1 else 0
        fresh = [a for a, _ in best_first if a >= 81 and not any(
            r == goal for r, _ in state.apply(a).legal_destinations())][:4]
    return (fresh or candidates)[:64], direct, repeated, forced


def decide(state, net, seen, rng=None):
    candidates, direct, repeated, forced = root_candidates(state, net, seen)
    ply = len(state.history)
    temperature = 0. if rng is None or ply >= 24 else 1. if ply < 12 else .5
    noise = rng is not None and ply < 12 and len(candidates) > 1
    info = dict(temperature=temperature, root_noise=noise, direct_repeat=direct in repeated,
                must_wall=forced is not None and bool((forced >= 81).all()))
    if len(candidates) == 1:
        move = candidates[0]
        return move, [[move, 1]], info
    root = search_root(state, net, 64, root_actions=candidates, visit_each=True,
                       noise=(rng, .25, 10.) if noise else None)
    if temperature:
        weights = root.visits.astype(float) ** (1 / temperature)
        idx = rng.choice(len(weights), p=weights / weights.sum())
    else:
        tied = np.flatnonzero(root.visits == root.visits.max())
        idx = tied[root.prior[tied].argmax()]
    counts = [[int(a), int(n)] for a, n in zip(root.actions, root.visits, strict=True) if n]
    return int(root.actions[idx]), counts, info
