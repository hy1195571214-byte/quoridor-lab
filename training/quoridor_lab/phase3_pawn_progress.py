"""Check a voluntary pawn detour against the opponent's best one-ply route reply."""
import numpy as np

from .endgame_features import destination_distances
from .goal_defense import eligible_actions
from .level1_arena import SearchPosition
from .rules import Action
from .train_level1 import repeats_pawn_moves


def worst_reply_margin(state, player):
    """Minimize the player's static path advantage over all legal replies."""
    position = SearchPosition(state.pawns, state.walls, state.remaining, state.turn)
    legal = position.legal_actions()
    pawns = [move for move in legal if move.kind == "move"]
    walls = [move for move in legal if move.kind != "move"]
    replies = pawns + position.rank_legal_walls(walls, 1) if walls else pawns
    opponent = 3 - player
    margins = []
    for move in replies:
        child = position.apply(move)
        if child.winner == opponent:
            return float("-inf")
        margins.append(child.distance(opponent) - child.distance(player))
    return min(margins)


def progress_checked_pawn(state, action, evaluate):
    """Prefer a shorter pawn route when even the strongest immediate reply leaves an advantage."""
    if action >= 81:
        return action

    actions, priors, _, _ = evaluate(state)
    if eligible_actions(state, actions) is not None:
        return action

    options = [(int(move), priority) for move, priority in zip(actions, priors, strict=True) if move < 81]
    if len(options) < 2:
        return action

    player = state.turn
    r, c = state.pawns[2 - player]
    horizontal, vertical = state.board_planes()[2:4].astype(np.uint8)
    distance = destination_distances(horizontal.tobytes(), vertical.tobytes(), 9 * r + c, 8 * (player - 1))
    own_r, own_c = state.pawns[player - 1]
    before = distance[9 * own_r + own_c]
    chosen = distance[action]
    if chosen < before:
        return action

    prior = next(p for move, p in options if move == action)
    alternatives = [move for move, p in options if distance[move] < before
                    and distance[move] <= chosen - 2 and p >= .25 * prior]
    if not alternatives:
        return action

    previous = worst_reply_margin(state.apply(action), player)
    best = action
    for move in alternatives:
        margin = worst_reply_margin(state.apply(move), player)
        if np.isfinite(margin) and margin >= previous + 1:
            previous = margin
            best = move
    return best


def break_pawn_repetition(state, action, evaluate, *, save_walls=False):
    """Choose a safe alternative to another turn of an observed pawn cycle."""
    if action >= 81 or not repeats_pawn_moves((*state.history, Action.from_id(action).notation)):
        return action

    actions, priors, _, _ = evaluate(state)
    allowed = eligible_actions(state, actions)
    if allowed is not None and len(allowed) <= 1:
        return int(allowed[0]) if len(allowed) else action

    player = state.turn
    opponent = 3 - player
    position = SearchPosition(state.pawns, state.walls, state.remaining, player)
    legal = position.legal_actions()
    pawns = [move for move in legal if move.kind == "move"]
    walls = position.rank_legal_walls([move for move in legal if move.kind != "move"], 8)
    weights = dict(zip(actions, priors, strict=True))
    own_distance = position.distance(player)
    other_distance = position.distance(opponent)
    alternatives = []
    for move in pawns + walls:
        if move.id == action or (allowed is not None and move.id not in allowed):
            continue
        if repeats_pawn_moves((*state.history, move.notation)):
            continue
        child = position.apply(move)
        if child.winner == player:
            return move.id
        if move.kind != "move" and (child.distance(player) > own_distance
                                   or child.distance(opponent) < other_distance + 2):
            continue
        margin = worst_reply_margin(child, player)
        if np.isfinite(margin):
            keep_wall = save_walls and state.remaining[opponent - 1] == 0 and move.kind == "move"
            alternatives.append((keep_wall, margin, float(weights[move.id]), move.id))
    return max(alternatives)[3] if alternatives else action
