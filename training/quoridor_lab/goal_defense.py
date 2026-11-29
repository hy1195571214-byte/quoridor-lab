"""Action features for learning to respond to an opponent's immediate goal threat."""
import numpy as np
import torch

from .fast_observation import ALL, BOTTOM, LEFT, RIGHT, TOP


def _bits(plane):
    return sum(1 << int(i) for i in np.flatnonzero(plane))


def _steps(pawn, edges):
    up, down, left, right = edges
    return ((pawn & up) >> 9, (pawn & down) << 9, (pawn & left) >> 1, (pawn & right) << 1)


def _goal_move(pawn, blocker, edges, goal):
    for direction, neighbor in enumerate(_steps(pawn, edges)):
        if neighbor == blocker:
            beyond = _steps(blocker, edges)
            if beyond[direction]:
                neighbor = beyond[direction]
            else:
                perpendicular = 2 if direction < 2 else 0
                neighbor = beyond[perpendicular] | beyond[perpendicular + 1]
        if neighbor & goal:
            return True
    return False


def defense_features(board, legal):
    """Return legal actions that prevent an immediate loss and actions winning now."""
    side = int(board[6, 0, 0])
    own = 1 << int(board[side].argmax())
    other = 1 << int(board[1 - side].argmax())
    their_goal, own_goal = (BOTTOM, TOP) if side == 0 else (TOP, BOTTOM)
    # Pawn moves travel at most two rows, including jumps.
    row = (other.bit_length() - 1) // 9
    if abs(row - (8 if side == 0 else 0)) > 2:
        return None
    down, right = _bits(board[2]), _bits(board[3])
    edges = (
        (ALL ^ TOP) & ~(down << 9),
        (ALL ^ BOTTOM) & ~down,
        (ALL ^ LEFT) & ~(right << 1),
        (ALL ^ RIGHT) & ~right,
    )
    if not _goal_move(other, own, edges, their_goal):
        return None
    safe = np.zeros(209, dtype=np.bool_)
    wins = np.zeros_like(safe)
    up, down, left, right = edges
    for action in np.flatnonzero(legal).tolist():
        if action < 81:
            dest = 1 << action
            wins[action] = bool(dest & own_goal)
            safe[action] = wins[action] or not _goal_move(other, dest, edges, their_goal)
        elif action < 145:
            r, c = divmod(action - 81, 8)
            blocked = 3 << (9 * r + c)
            safe[action] = not _goal_move(other, own, (up & ~(blocked << 9), down & ~blocked, left, right), their_goal)
        else:
            r, c = divmod(action - 145, 8)
            blocked = 513 << (9 * r + c)
            safe[action] = not _goal_move(other, own, (up, down, left & ~(blocked << 1), right & ~blocked), their_goal)
    return safe, wins


def eligible_actions(state, actions):
    """Return immediate winning actions or legal ways to prevent an opposing win."""
    player = state.turn
    goal = 0 if player == 1 else 8
    winning = actions[(actions < 81) & (actions // 9 == goal)]
    if len(winning):
        return winning
    if abs(state.pawns[2 - player][0] - (8 - goal)) <= 2:
        legal = np.zeros(209, dtype=bool)
        legal[actions] = True
        defense = defense_features(state.board_planes(), legal)
        if defense is not None and defense[0].any():
            return actions[defense[0][actions]]
    return None


def adjust_goal_defense(logits, boards, masks, weights):
    opponent = torch.where(boards[:, 6, 0, 0, None, None].bool(), boards[:, 0], boards[:, 1])
    row = opponent.flatten(1).argmax(1) // 9
    rows_to_goal = torch.where(boards[:, 6, 0, 0].bool(), row, 8 - row)
    candidates = (rows_to_goal <= 2).nonzero().flatten()
    if not len(candidates):
        return logits
    boards = boards[candidates].detach().cpu().numpy()
    masks = masks[candidates].detach().cpu().numpy()
    indices, bonuses = [], []
    for i, (board, legal) in enumerate(zip(boards, masks, strict=True)):
        features = defense_features(board, legal)
        if features is not None and features[0].any():
            indices.append(i)
            bonuses.append(np.stack(features, axis=-1))
    if not indices:
        return logits
    index = candidates[indices]
    bonus = torch.as_tensor(np.stack(bonuses), device=logits.device, dtype=logits.dtype) @ weights
    return torch.index_add(logits, 0, index, bonus)
