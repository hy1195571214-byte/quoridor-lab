"""Recognize short pawn-only wins against every legal opposing reply."""
from functools import lru_cache

import numpy as np

from .goal_defense import eligible_actions
from .level1_arena import MAX_PLIES, SearchPosition
from .rules import Action


def _pawn_goal_search(player):
    goal = 8 * (player - 1)

    @lru_cache(maxsize=None)
    def forced(current, depth):
        if current.winner is not None:
            return current.winner == player
        if depth == 0:
            return False

        ours = current.turn == player
        turns = (depth + int(ours)) // 2
        if abs(current.pawns[player - 1][0] - goal) > 2 * turns:
            return False
        if ours:
            destinations = sorted(current.legal_destinations(), key=lambda rc: (abs(rc[0] - goal), rc[1]))
            return any(forced(current.apply(Action("move", r, c)), depth - 1) for r, c in destinations)

        their_goal = 8 - goal
        if any(r == their_goal for r, _ in current.legal_destinations()):
            return False
        return all(forced(current.apply(reply), depth - 1) for reply in current.legal_actions())

    return forced


def win_checked_move(state, action):
    """Replace a move only when a pawn alternative has a shorter forced win."""
    player = state.turn
    opponent = 3 - player
    limit = 5 if state.remaining[opponent - 1] == 0 else 3
    plies = min(limit, MAX_PLIES - len(state.history))
    if plies <= 0:
        return action

    goal = 8 * (player - 1)
    if abs(state.pawns[player - 1][0] - goal) > 2 * ((plies + 1) // 2):
        return action

    position = SearchPosition(state.pawns, state.walls, state.remaining, player)
    forced = _pawn_goal_search(player)
    original = position.apply(Action.from_id(int(action)))
    destinations = sorted(position.legal_destinations(), key=lambda rc: (abs(rc[0] - goal), rc[1]))
    alternatives = [(move.id, position.apply(move)) for move in
                    (Action("move", r, c) for r, c in destinations) if move.id != action]
    for depth in range(1, plies + 1, 2):
        if forced(original, depth - 1):
            return action
        for move, child in alternatives:
            if forced(child, depth - 1):
                return move
    return action


def avoid_short_pawn_loss(state, action, evaluate=None):
    """Search for alternatives when the current move concedes a proved quick goal."""
    player = state.turn
    attacker = 3 - player
    depth = min(3, MAX_PLIES - len(state.history) - 1)
    row = state.pawns[attacker - 1][0]
    if depth <= 0 or abs(row - 8 * (attacker - 1)) > 2 * ((depth + 1) // 2):
        return action

    position = SearchPosition(state.pawns, state.walls, state.remaining, player)
    forced = _pawn_goal_search(attacker)
    if not forced(position.apply(Action.from_id(int(action))), depth):
        return action

    legal = position.legal_actions()
    allowed = eligible_actions(state, np.array([move.id for move in legal]))
    if allowed is None:
        pawns = [move for move in legal if move.kind == "move"]
        walls = [move for move in legal if move.kind != "move"]
        candidates = pawns + position.rank_legal_walls(walls, 12)
    else:
        candidates = [move for move in legal if move.id in allowed]

    preferences = {}
    if evaluate is not None:
        actions, priors, _, _ = evaluate(state)
        preferences = dict(zip(actions, priors, strict=True))

    best = None
    for move in candidates:
        if move.id == action:
            continue
        child = position.apply(move)
        if child.winner is not None:
            return move.id
        if forced(child, depth):
            continue
        margin = child.distance(attacker) - child.distance(player)
        score = (margin, preferences.get(move.id, 0.), move.id)
        if best is None or score > best:
            best = score
    return best[2] if best is not None else action


def check_short_goal_tactics(state, action, evaluate):
    preferred = win_checked_move(state, action)
    return preferred if preferred != action else avoid_short_pawn_loss(state, action, evaluate)
