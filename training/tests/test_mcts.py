import unittest
from dataclasses import dataclass

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@dataclass(frozen=True)
class ToyState:
    path: tuple = ()
    turn: int = 1
    winner: int | None = None
    history: tuple = ()

    def apply(self, action):
        path = self.path + (action,)
        # Only action 10 allows player two to win on the next turn.
        winner = 2 if path == (10, 30) else 1 if path == (20, 30, 40) else None
        return ToyState(path, 3 - self.turn, winner, self.history + (action,))


@unittest.skipUnless(torch is not None, "Learning dependencies required")
class MCTSTests(unittest.TestCase):
    def test_opponent_value_and_terminal_backup(self):
        from quoridor_lab.mcts import choose

        def evaluator(state):
            legal = [10, 20] if not state.path else [30] if len(state.path) == 1 else [40]
            return np.array(legal), np.ones(len(legal)) / len(legal), 0., legal[0]

        for _ in range(2):
            self.assertEqual(choose(ToyState(), evaluator, simulations=32), (20, 32))

    def test_ply_cap_is_neutral_and_goal_takes_precedence(self):
        from quoridor_lab.mcts import choose, terminal_value

        self.assertEqual(terminal_value(ToyState(history=(0,) * 256)), 0.)
        self.assertEqual(terminal_value(ToyState(turn=2, winner=1, history=(0,) * 256)), -1.)
        def only_root(state):
            self.assertEqual(len(state.history), 255)
            return np.array([10]), np.ones(1), .1, 10
        self.assertEqual(choose(ToyState(history=(0,) * 255), only_root, simulations=4), (10, 4))

    def test_search_respects_subset_only_at_the_root(self):
        from quoridor_lab.mcts import choose

        def evaluator(state):
            actions = [10, 20] if not state.path else [30] if len(state.path) == 1 else [40]
            legal = np.array(actions)
            return legal, np.ones(len(legal)) / len(legal), 0., legal[0]

        self.assertEqual(choose(ToyState(), evaluator, simulations=8, root_actions=[20]), (20, 8))
        with self.assertRaises(ValueError):
            choose(ToyState(), evaluator, simulations=8, root_actions=[40])

    def test_wall_search_preserves_legal_block_and_ordinary_pawn_move(self):
        from quoridor_lab.fast_observation import fast_action_mask
        from quoridor_lab.mcts import choose_wall_mcts
        from quoridor_lab.rules import State

        def evaluator(state):
            actions = np.flatnonzero(fast_action_mask(state))
            return actions, np.ones(len(actions)) / len(actions), 0., next(int(a) for a in actions if a < 81)

        ordinary = State()
        self.assertEqual(choose_wall_mcts(ordinary, evaluator), (evaluator(ordinary)[3], 0))
        danger = State(pawns=((4, 5), (7, 4)))
        action, visits = choose_wall_mcts(danger, evaluator, simulations=16)
        self.assertGreaterEqual(visits, 16)
        self.assertGreaterEqual(action, 81)
        after = danger.apply(action)
        self.assertTrue(all(row != 8 for row, _ in after.legal_destinations()))

    def test_guarded_wall_search_uses_the_reference_wall_and_requires_a_clear_gain(self):
        from unittest.mock import patch

        from quoridor_lab.fast_observation import fast_action_mask
        from quoridor_lab.mcts import choose_guarded_wall_mcts
        from quoridor_lab.rules import Action, State

        state = State.from_moves(
            "f1 d9 e1 e9 e2 f9 e3 f8 d3 f7 d4 f6 d5 f5 d6 hc7 d7 vd6 d6 ha7 d5 vd4 d4 hc3 c4 vb3 c5".split()
        )
        actions = np.flatnonzero(fast_action_mask(state))
        preferred = Action.parse("ha1").id
        self.assertIn(preferred, actions)

        def evaluator(position):
            return actions, np.ones(len(actions)) / len(actions), 0., preferred

        def score(action):
            child = state.apply(action)
            return child.distance(state.turn), child.distance(3 - state.turn)

        with patch("quoridor_lab.mcts.choose", return_value=(preferred, 64)) as search:
            choose_guarded_wall_mcts(state, evaluator)
        self.assertTrue(search.called)
        candidates = search.call_args.kwargs["root_actions"]
        self.assertGreater(len(candidates), 1)
        self.assertEqual(candidates[0], preferred)
        own, other = score(preferred)
        for action in candidates[1:]:
            new_own, new_other = score(action)
            self.assertGreaterEqual(action, 81)
            self.assertLessEqual(new_own, own)
            self.assertGreaterEqual(new_other - new_own, other - own + 2)

    def test_guarded_wall_search_repairs_an_unsafe_pawn_choice(self):
        from quoridor_lab.fast_observation import fast_action_mask
        from quoridor_lab.mcts import choose_guarded_wall_mcts
        from quoridor_lab.rules import State

        def evaluator(state):
            actions = np.flatnonzero(fast_action_mask(state))
            return actions, np.ones(len(actions)) / len(actions), 0., next(int(a) for a in actions if a < 81)

        state = State(pawns=((4, 5), (7, 4)))
        action, _ = choose_guarded_wall_mcts(state, evaluator)
        self.assertGreaterEqual(action, 81)
        self.assertTrue(all(row != 8 for row, _ in state.apply(action).legal_destinations()))

    def test_route_checked_wall_only_replaces_a_voluntary_ineffective_wall(self):
        from quoridor_lab.mcts import route_checked_wall
        from quoridor_lab.rules import Action, State

        state = State.from_moves(
            "d1 d9 d2 c9 e2 c8 hb5 c7 e3 c6 e4 d6 e5 d5 hg2 f5 e6 f4 e7 hd7 he2 hf7 "
            "f7 hb7 e7 f3 e6 e3 e7 d3 hc2 c3".split()
        )
        old = Action.parse("hc1").id
        new = route_checked_wall(state, old)
        self.assertEqual(Action.from_id(new).notation, "ha2")
        self.assertLessEqual(state.apply(new).distance(state.turn), state.distance(state.turn))
        self.assertGreaterEqual(state.apply(new).distance(3 - state.turn),
                                state.apply(old).distance(3 - state.turn) + 2)

        threat = State(pawns=((4, 5), (7, 4)))
        defense = Action.parse("hd1").id
        self.assertFalse(any(row == 8 for row, _ in threat.apply(defense).legal_destinations()))
        self.assertEqual(route_checked_wall(threat, defense), defense)

    def test_pawn_progress_checks_the_opponents_strongest_legal_reply(self):
        from quoridor_lab.fast_observation import fast_action_mask
        from quoridor_lab.phase3_pawn_progress import progress_checked_pawn, worst_reply_margin
        from quoridor_lab.rules import Action, State

        state = State.from_moves("f1 f9 g1 f8 g2 f9 g3 e9".split())
        original = Action.parse("g2").id
        expected = Action.parse("g4").id

        def evaluate(position):
            actions = np.flatnonzero(fast_action_mask(position))
            return actions, np.ones(len(actions)) / len(actions), 0., original

        self.assertEqual(progress_checked_pawn(state, original, evaluate), expected)
        self.assertEqual(progress_checked_pawn(state, expected, evaluate), expected)
        for action in (original, expected):
            replied = state.apply(action)
            outcomes = [replied.apply(reply) for reply in replied.legal_actions()]
            expected_margin = min(p.distance(2) - p.distance(1) for p in outcomes)
            self.assertEqual(worst_reply_margin(replied, 1), expected_margin)

        threat = State(pawns=((4, 5), (7, 4)))
        defense = Action.parse("hd1").id
        self.assertEqual(progress_checked_pawn(threat, defense, evaluate), defense)

    def test_pawn_repetition_leaves_a_real_cycle_with_a_legal_move(self):
        from quoridor_lab.fast_observation import fast_action_mask
        from quoridor_lab.phase3_pawn_progress import break_pawn_repetition
        from quoridor_lab.phase3_round import pawn_cycle_alternative
        from quoridor_lab.rules import Action, State
        from quoridor_lab.train_level1 import repeats_pawn_moves

        state = State(pawns=((2, 5), (2, 7)), remaining=(0, 5), turn=2,
                      walls=(("h", 0, 2), ("h", 0, 4), ("h", 0, 7), ("h", 1, 3),
                             ("h", 1, 6), ("h", 3, 5), ("h", 7, 1), ("h", 7, 3),
                             ("h", 7, 5), ("h", 7, 7), ("v", 0, 5), ("v", 2, 2),
                             ("v", 3, 4), ("v", 4, 2), ("v", 6, 2)),
                      history=("h6", "g7", "h7", "f7") * 2)
        original = Action.parse("h6").id

        def evaluate(position):
            actions = np.flatnonzero(fast_action_mask(position))
            return actions, np.ones(len(actions)) / len(actions), 0., original

        self.assertTrue(repeats_pawn_moves(state.apply(original).history))
        alternate = break_pawn_repetition(state, original, evaluate)
        self.assertNotEqual(alternate, original)
        self.assertFalse(repeats_pawn_moves(state.apply(alternate).history))
        self.assertFalse(any(row == 0 for row, _ in state.apply(alternate).legal_destinations()))
        saved_wall = break_pawn_repetition(state, original, evaluate, save_walls=True)
        self.assertLess(saved_wall, 81)
        self.assertFalse(repeats_pawn_moves(state.apply(saved_wall).history))
        self.assertEqual(pawn_cycle_alternative(state, original, evaluate), saved_wall)

    def test_short_forced_pawn_win_survives_every_reply(self):
        from quoridor_lab.phase3_forced_goal import win_checked_move
        from quoridor_lab.rules import Action, State

        state = State(pawns=((2, 4), (5, 4)), remaining=(0, 0), history=("",) * 253)
        original = Action.parse("e6").id
        advance = Action.parse("e8").id
        self.assertEqual(win_checked_move(state, original), advance)
        child = state.apply(advance)
        for reply in child.legal_actions():
            current = child.apply(reply)
            immediate = win_checked_move(current, Action.parse("e7").id)
            self.assertEqual(current.apply(immediate).winner, 1)

        threat = State(pawns=((2, 4), (7, 4)), remaining=(1, 0))
        defense = Action.parse("hd1").id
        self.assertEqual(win_checked_move(threat, defense), defense)

        capped = State(pawns=state.pawns, remaining=state.remaining, history=("",) * 254)
        self.assertEqual(win_checked_move(capped, original), original)

    def test_short_pawn_loss_allows_a_proactive_defense_from_replay(self):
        from quoridor_lab.phase3_forced_goal import avoid_short_pawn_loss
        from quoridor_lab.rules import Action, State

        state = State.from_moves("e2 d9 e3 e9 f3 f9 he8 e9 f4 hg3 f5 f9 f6 hh4 f7 g9 g7".split())
        original = Action.parse("g8").id
        defense = Action.parse("hg7").id

        def can_force_goal(attacking):
            for r, c in attacking.legal_destinations():
                first = attacking.apply(Action("move", r, c))
                if first.winner == 1:
                    return True
                responses = [first.apply(move) for move in first.legal_actions()]
                if all(not reply.winner and any(row == 0 for row, _ in reply.legal_destinations())
                       for reply in responses):
                    return True
            return False

        self.assertTrue(can_force_goal(state.apply(original)))
        self.assertEqual(avoid_short_pawn_loss(state, original), defense)
        self.assertFalse(can_force_goal(state.apply(defense)))

    def test_checkpoint_evaluator_uses_legal_actions_and_changes_no_weights(self):
        from quoridor_lab.mcts import choose, FrozenEvaluator
        from quoridor_lab.rules import State
        from quoridor_lab.train_phase1 import ActorCritic

        state = State.from_moves(("e2", "e8", "he5"))
        for arch in ("mlp", "cnn32"):
            model = ActorCritic(arch)
            params = {k: v.clone() for k, v in model.state_dict().items()}
            net = FrozenEvaluator(model, 1.)
            legal, priors, value, greedy = net(state)
            self.assertEqual(set(legal), set(np.flatnonzero(state.action_mask())))
            self.assertAlmostEqual(float(priors.sum()), 1., places=5)
            self.assertIn(greedy, legal)
            move, n = choose(state, net, time_ms=.1)
            self.assertIn(move, legal)
            self.assertGreaterEqual(n, 1)
            for key, v in params.items():
                torch.testing.assert_close(v, model.state_dict()[key])
