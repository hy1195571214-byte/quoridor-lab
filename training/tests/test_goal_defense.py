import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from quoridor_lab.fast_observation import training_observation
from quoridor_lab.rules import Action, State


@unittest.skipUnless(torch is not None, "Learning dependencies required")
class GoalDefenseTests(unittest.TestCase):
    def test_legal_replies_agree_with_rules_including_jumps(self):
        from quoridor_lab.goal_defense import defense_features

        threats = [
            State(pawns=((4, 5), (7, 4))),
            State(pawns=((7, 4), (6, 4))),
            State(pawns=((2, 4), (1, 4)), turn=2),
            State(pawns=((8, 4), (7, 4)), walls=(("v", 6, 4),)),
        ]
        for state in threats:
            observation = training_observation(state)
            safe, wins = defense_features(observation["board"], observation["action_mask"])
            goal = 0 if state.turn == 2 else 8
            for code in np.flatnonzero(observation["action_mask"]).tolist():
                after = state.apply(code)
                expected = bool(after.winner) or not any(r == goal for r, _ in after.legal_destinations())
                self.assertEqual(bool(safe[code]), expected, (state, code))
                self.assertEqual(bool(wins[code]), bool(after.winner))

    def test_fitted_weights_roundtrip_and_only_change_threatened_positions(self):
        from quoridor_lab.train_phase1 import ActorCritic

        observations = [training_observation(state) for state in
                        (State(), State(pawns=((4, 5), (7, 4))))]
        board = torch.from_numpy(np.stack([s["board"] for s in observations]))
        mask = torch.from_numpy(np.stack([s["action_mask"] for s in observations])).bool()
        a = ActorCritic("mlp")
        old_logits, old_values = a(board, mask)
        old_state = a.state_dict()
        a.goal_defense_weights = torch.tensor([80., 30.])
        b = ActorCritic("mlp")
        b.load_state_dict(a.state_dict())
        new_logits, new_values = b(board, mask)
        torch.testing.assert_close(new_values, old_values)
        torch.testing.assert_close(new_logits[0], old_logits[0])
        self.assertAlmostEqual((new_logits - old_logits)[1, Action.parse("he1").id].detach().item(), 80.)
        self.assertTrue(torch.isneginf(new_logits[~mask]).all())
        b.load_state_dict(old_state)
        torch.testing.assert_close(b(board, mask)[0], old_logits)
