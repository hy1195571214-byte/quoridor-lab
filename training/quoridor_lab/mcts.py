"""Deterministic PUCT inference using a frozen PPO policy and its side-to-move critic."""
from collections import OrderedDict
from dataclasses import dataclass, field
from math import sqrt
from time import perf_counter_ns

import numpy as np
import torch

from .fast_observation import training_observation
from .level1_arena import MAX_PLIES, balance_action_families


def position_key(state):
    return state.pawns, state.walls, state.remaining, state.turn, len(state.history)


class FrozenEvaluator:
    def __init__(self, model, balance, temperature=2.0, cache_size=16384):
        self.model = model.eval()
        self.balance = balance
        self.temperature = temperature
        self.cache_size = cache_size
        self.cache = OrderedDict()

    @torch.inference_mode()
    def __call__(self, state):
        key = position_key(state)
        if self.cache_size and key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        obs = training_observation(state)
        board = torch.from_numpy(obs["board"])[None]
        mask = torch.from_numpy(obs["action_mask"])[None].bool()
        logits, value = self.model(board, mask)
        logits = balance_action_families(logits, mask, self.balance)
        actions = np.flatnonzero(obs["action_mask"])
        priors = (logits / self.temperature).softmax(-1)[0].numpy()[actions]
        # Keep the original greedy tie-breaking order even for numerically equal priors.
        greedy = int(logits.argmax(1).item())
        result = actions, priors, float(value.clamp(-1, 1).item()), greedy
        if self.cache_size:
            self.cache[key] = result
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return result


@dataclass(slots=True)
class Node:
    state: object
    actions: np.ndarray
    prior: np.ndarray
    value: float
    visits: np.ndarray
    mean: np.ndarray
    total: int = 0
    children: dict = field(default_factory=dict)

    @classmethod
    def expand(cls, state, evaluate, allowed_actions=None):
        actions, prior, value, _ = evaluate(state)
        if allowed_actions is not None:
            allowed = np.isin(actions, allowed_actions)
            actions, prior = actions[allowed], prior[allowed]
            if not len(actions):
                raise ValueError("At least one legal root action is required")
            total = prior.sum()
            prior = prior / total if total else np.full(len(actions), 1. / len(actions))
        return cls(state, actions, prior, value, np.zeros(len(actions), dtype=np.int32),
                   np.full(len(actions), value, dtype=np.float64))


def terminal_value(state):
    if state.winner is not None:
        return 1.0 if state.winner == state.turn else -1.0
    if len(state.history) >= MAX_PLIES:
        return 0.0
    return None


def choose(state, evaluate, simulations=None, *, time_ms=None, exploration=1.5, root_actions=None):
    """Start a fresh tree. A timed decision includes root expansion and finishes its last simulation."""
    root = search_root(state, evaluate, simulations, time_ms=time_ms, exploration=exploration,
                       root_actions=root_actions)
    tied = np.flatnonzero(root.visits == root.visits.max())
    best = tied[root.prior[tied].argmax()]
    return int(root.actions[best]), root.total


def search_root(state, evaluate, simulations=None, *, time_ms=None, exploration=1.5, root_actions=None,
                noise=None, visit_each=True):
    """Return the root visits. Self-play can blend seeded noise into eligible priors."""
    if (simulations is None) == (time_ms is None):
        raise ValueError("Specify exactly one search budget")
    if simulations is not None and simulations < 1 or time_ms is not None and time_ms <= 0:
        raise ValueError("The search budget must be positive")
    if terminal_value(state) is not None:
        raise ValueError("A finished position has no decision")
    deadline = None if time_ms is None else perf_counter_ns() + int(time_ms * 1e6)
    root = Node.expand(state, evaluate, root_actions)
    if noise is not None and len(root.actions) > 1:
        rng, fraction, concentration = noise
        root.prior = (1 - fraction) * root.prior + fraction * rng.dirichlet(
            np.full(len(root.actions), concentration / len(root.actions)))
    # Compare every shortlisted move before visits can concentrate on one branch.
    root_order = np.argsort(-root.prior, kind="stable") if root_actions is not None and visit_each else ()
    while True:
        node = root
        path = []
        while True:
            scores = node.mean + exploration * sqrt(node.total + 1) * node.prior / (1 + node.visits)
            index = int(root_order[root.total]) if node is root and root.total < len(root_order) else int(scores.argmax())
            path.append((node, index))
            child = node.children.get(index)
            if child is None:
                child_state = node.state.apply(int(node.actions[index]))
                value = terminal_value(child_state)
                if value is None:
                    child = Node.expand(child_state, evaluate)
                    value = child.value
                else:
                    child = value
                node.children[index] = child
                break
            if isinstance(child, float):
                value = child
                break
            node = child
        for parent, index in reversed(path):
            value = -value
            parent.total += 1
            parent.visits[index] += 1
            parent.mean[index] += (value - parent.mean[index]) / parent.visits[index]
        if (deadline is None and root.total == simulations) or (deadline is not None and perf_counter_ns() >= deadline):
            break
    return root


def choose_wall_mcts(state, evaluate, simulations=64):
    """Search wall decisions, with pawn moves retained as alternatives."""
    from .goal_defense import defense_features

    actions, prior, _, direct = evaluate(state)
    ours = state.turn
    goal_row = 0 if ours == 1 else 8
    winning = [int(a) for a in actions if a < 81 and a // 9 == goal_row]
    if winning:
        return (direct if direct in winning else winning[0]), 0
    if not np.any(actions >= 81):
        return direct, 0

    other_row = state.pawns[2 - ours][0]
    defense = None
    if abs(other_row - (8 - goal_row)) <= 2:
        mask = np.zeros(209, dtype=bool)
        mask[actions] = True
        defense = defense_features(state.board_planes(MAX_PLIES), mask)

    if defense is not None and defense[0].any():
        safe = defense[0]
        if direct < 81 and safe[direct]:
            return direct, 0
        candidates = actions[safe[actions]]
    elif direct < 81:
        return direct, 0
    else:
        ordered = actions[np.argsort(-prior, kind="stable")]
        # Give both action families time at the root in an ordinary wall decision.
        candidates = np.concatenate((ordered[ordered >= 81][:6], ordered[ordered < 81][:2]))

    if len(candidates) == 1:
        return int(candidates[0]), 0
    return choose(state, evaluate, simulations=max(simulations, len(candidates)), root_actions=candidates)


def choose_guarded_wall_mcts(state, evaluate, simulations=64, *, search=None):
    """Keep the model's wall unless a stronger wall merits a search."""
    from .goal_defense import defense_features
    from .level1_arena import SearchPosition
    from .rules import Action

    if search is None:
        search = choose
    actions, _, _, direct = evaluate(state)
    player = state.turn
    goal_row = 0 if player == 1 else 8
    winning = [int(a) for a in actions if a < 81 and a // 9 == goal_row]
    if winning:
        return (direct if direct in winning else winning[0]), 0

    safe = None
    if abs(state.pawns[2 - player][0] - (8 - goal_row)) <= 2:
        mask = np.zeros(209, dtype=bool)
        mask[actions] = True
        defense = defense_features(state.board_planes(MAX_PLIES), mask)
        if defense is not None and defense[0].any():
            safe = defense[0]
            actions = actions[safe[actions]]
            if not safe[direct]:
                if len(actions) == 1:
                    return int(actions[0]), 0
                return search(state, evaluate, simulations=max(simulations, len(actions)), root_actions=actions)
    if direct < 81:
        return direct, 0

    position = SearchPosition(state.pawns, state.walls, state.remaining, state.turn)
    walls = [Action.from_id(int(a)) for a in actions if a >= 81]
    reference = position.apply(Action.from_id(direct))
    own_distance = reference.distance(player)
    margin = reference.distance(3 - player) - own_distance
    candidates = [direct]
    for wall in position.rank_legal_walls(walls, 8):
        if wall.id == direct:
            continue
        variant = position.apply(wall)
        ours = variant.distance(player)
        if ours <= own_distance and variant.distance(3 - player) - ours >= margin + 2:
            candidates.append(wall.id)
    if len(candidates) == 1:
        return direct, 0
    return search(state, evaluate, simulations=max(simulations, len(candidates)), root_actions=candidates)


def choose_route_checked_wall_mcts(state, evaluate, simulations=64):
    """Replace an ineffective voluntary wall only when a legal wall clearly blocks more."""
    action, searched = choose_guarded_wall_mcts(state, evaluate, simulations)
    return route_checked_wall(state, action), searched


def choose_route_checked_global_mcts(state, evaluate, simulations=64):
    from .goal_defense import eligible_actions

    action, searched = choose(state, evaluate, simulations)
    allowed = eligible_actions(state, evaluate(state)[0])
    if allowed is not None and action not in allowed:
        action, extra = choose_guarded_wall_mcts(state, evaluate, simulations)
        searched += extra
    return route_checked_wall(state, action), searched


def route_checked_wall(state, action):
    from .fast_observation import fast_action_mask
    from .level1_arena import SearchPosition
    from .rules import Action

    if action < 81:
        return action

    side = state.turn
    opponent = 3 - side
    goal = 0 if opponent == 1 else 8
    if any(row == goal for row, _ in state.legal_destinations(opponent)):
        return action
    position = SearchPosition(state.pawns, state.walls, state.remaining, side)
    reference = position.apply(Action.from_id(action))
    opposing_distance = reference.distance(opponent)
    if opposing_distance > position.distance(opponent):
        return action

    own_limit = min(reference.distance(side), position.distance(side))
    mask = fast_action_mask(state)
    walls = [Action.from_id(i) for i in range(81, 209) if mask[i] and i != action]
    for wall in position.rank_legal_walls(walls, 8):
        child = position.apply(wall)
        if child.distance(side) > own_limit or child.distance(opponent) < opposing_distance + 2:
            continue
        if not any(row == goal for row, _ in state.apply(wall).legal_destinations()):
            return wall.id
    return action
