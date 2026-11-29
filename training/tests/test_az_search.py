import gzip
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install the learning extra for AlphaZero search tests")

from quoridor_lab.az_search import MODE, board_key, decide, opening_history, root_candidates
from quoridor_lab.fast_observation import fast_action_mask
from quoridor_lab.goal_defense import eligible_actions
from quoridor_lab.rules import Action, State
from quoridor_lab.phase3_selfplay import samples_from_replays


def net(state):
    actions = np.flatnonzero(fast_action_mask(state))
    return actions, np.ones(len(actions)) / len(actions), 0., int(actions[0])


class RestartTests(unittest.TestCase):
    def test_prefix_repetitions_exclude_third_visit_before_search(self):
        state, seen = opening_history(["e2", "e8", "d2", "d8", "e2", "e8", "d2", "d8", "e2", "e8"])
        repeat = Action.parse("d2").id
        self.assertEqual(seen[board_key(state.apply(repeat))], 2)
        choices, _, blocked, _ = root_candidates(state, net, seen)
        self.assertIn(repeat, blocked)
        self.assertNotIn(repeat, choices)
        self.assertIn(Action.parse("e3").id, choices)

    def test_temperature_uses_board_ply_and_arena_is_deterministic(self):
        for ply, expected in [(0, 1.), (11, 1.), (12, .5), (23, .5), (24, 0.)]:
            state = State(history=("e2",) * ply)
            _, seen = opening_history([])
            _, counts, info = decide(state, net, seen, np.random.default_rng(3))
            self.assertEqual(info["temperature"], expected)
            self.assertEqual(info["root_noise"], ply < 12)
            self.assertEqual(sum(n for _, n in counts), 64)
            self.assertTrue(any(a >= 81 for a, _ in counts))
        move, counts, info = decide(state, net, seen)
        self.assertEqual(dict(counts)[move], max(dict(counts).values()))
        self.assertFalse(info["root_noise"])

    def test_forced_winning_move_even_when_history_is_marked(self):
        state = State(pawns=((1, 4), (7, 4)))
        _, seen = opening_history([])
        win = Action.parse("e9").id
        seen[board_key(state.apply(win))] = 2
        self.assertEqual(decide(state, net, seen)[0], win)

    def test_only_search_distributions_train_policy_and_repeat_has_one_vote(self):
        moves = "e2 e8 d2 d8 e2 e8 e3".split()
        tail = State.from_moves(moves)
        while not tail.winner and len(moves) < 256:
            actions = np.flatnonzero(fast_action_mask(tail))
            forced = eligible_actions(tail, actions)
            choices = (forced if forced is not None else actions[actions < 81]).tolist()
            action = min(choices, key=lambda a: tail.apply(a).distance(tail.turn))
            moves.append(Action.from_id(action).notation)
            tail = tail.apply(action)
        self.assertIsNotNone(tail.winner)
        state = State()
        rows = []
        for i, move in enumerate(moves):
            action = Action.parse(move).id
            legal = fast_action_mask(state)
            counts = [[action, 64 if i in (2, 6) else 1]]
            rows.append(dict(legal=np.packbits(legal).tobytes().hex(), counts=counts))
            state = state.apply(move)
        with TemporaryDirectory() as folder:
            with gzip.open(Path(folder) / "game-000.json.gz", "wt") as f:
                json.dump(dict(moves=moves, opening=[], winner=tail.winner, visits=rows, teacher=MODE), f)
            data, *_ = samples_from_replays(Path(folder), 1, teacher=MODE)
        self.assertEqual(data[4].sum().item(), 1.)
        self.assertEqual(data[2][2, Action.parse("d2").id].item(), .5)
        self.assertEqual(data[2][2, Action.parse("e3").id].item(), .5)
        self.assertEqual(data[5].sum().item(), len(moves))
