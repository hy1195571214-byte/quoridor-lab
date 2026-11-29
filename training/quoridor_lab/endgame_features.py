"""Path features for training a late-game action preference from long rollouts."""
from collections import deque
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=256)
def _wall_neighbors(horizontal, vertical):
    adjacent = []
    for i in range(81):
        r, c = divmod(i, 9)
        neighbors = []
        if r and not horizontal[i - 9]:
            neighbors.append(i - 9)
        if r < 8 and not horizontal[i]:
            neighbors.append(i + 9)
        if c and not vertical[i - 1]:
            neighbors.append(i - 1)
        if c < 8 and not vertical[i]:
            neighbors.append(i + 1)
        adjacent.append(tuple(neighbors))
    return tuple(adjacent)


@lru_cache(maxsize=8192)
def destination_distances(horizontal, vertical, opponent, goal_row):
    """Distances with a stationary opponent, respecting adjacent jumps and diagonal detours."""
    adjacent = _wall_neighbors(horizontal, vertical)
    reverse = [[] for _ in adjacent]
    for i, neighbors in enumerate(adjacent):
        if i == opponent:
            continue
        if opponent in neighbors:
            for dest in neighbors:
                if dest != opponent:
                    reverse[dest].append(i)
            behind = opponent + (opponent - i)
            if behind in adjacent[opponent]:
                reverse[behind].append(i)
            else:
                for dest in adjacent[opponent]:
                    if dest != i:
                        reverse[dest].append(i)
        else:
            for dest in neighbors:
                reverse[dest].append(i)
    distances = [99] * 81
    queue = deque(i for i in range(9 * goal_row, 9 * goal_row + 9) if i != opponent)
    for i in queue:
        distances[i] = 0
    while queue:
        i = queue.popleft()
        for src in reverse[i]:
            if distances[src] == 99:
                distances[src] = distances[i] + 1
                queue.append(src)
    return np.asarray(distances, dtype=np.int16)


def action_features(boards, masks):
    features = np.zeros((len(boards), 209, 2), dtype=np.float32)
    for i, (board, legal) in enumerate(zip(boards, masks, strict=True)):
        side = int(board[6, 0, 0])
        horizontal, vertical = board[2:4].astype(np.uint8)
        walls = horizontal.tobytes(), vertical.tobytes()
        other = int(board[1 - side].argmax())
        dest = destination_distances(*walls, other, 8 * side)
        moves = np.flatnonzero(legal[:81])
        if not len(moves):
            continue
        if dest[moves].min() == 99:
            dest = destination_distances(*walls, -1, 8 * side)
        features[i, moves, 0] = 1.
        features[i, moves, 1] = np.maximum(-16, dest[moves].min() - dest[moves])
    return features


def adjust_logits(logits, boards, masks, weights):
    # Ordinary positions retain their logits. The ply plane already exists in both architectures.
    fraction = ((boards[:, 7, 0, 0] - 32 / 256) * 4).clamp(0, 1)
    indices = torch.nonzero(fraction > 0).flatten()
    if not len(indices):
        return logits
    selected = logits[indices]
    legal = masks[indices]
    features = action_features(boards[indices].detach().cpu().numpy(), legal.detach().cpu().numpy())
    bonus = torch.as_tensor(features, device=logits.device, dtype=logits.dtype) @ weights
    centered = selected - selected.masked_fill(~legal, -torch.inf).amax(1, keepdim=True).nan_to_num()
    # Limit the leverage of extrapolated board logits only as the late-game features phase in.
    delta = centered.clamp(-12., 0.) - centered + bonus
    return torch.index_add(logits, 0, indices, fraction[indices, None] * delta)
