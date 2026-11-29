import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "Install learning dependencies for policy tests")
class EndgameFeaturesTests(unittest.TestCase):
    def test_destination_costs_match_rules_on_a_blocked_jump(self):
        from collections import deque
        from dataclasses import replace
        from quoridor_lab.endgame_features import destination_distances
        from quoridor_lab.rules import State

        state = State(pawns=((4, 4), (3, 4)), walls=(("h", 2, 4),))
        walls = tuple(x.astype("uint8").tobytes() for x in state.board_planes()[2:4])
        distances = destination_distances(*walls, 31, 0)
        for start in ((4, 4), (2, 4), (6, 6)):
            queue = deque([(start, 0)])
            seen = {start}
            while queue:
                cell, length = queue.popleft()
                if cell[0] == 0:
                    break
                current = replace(state, pawns=(cell, state.pawns[1]))
                for dest in current.legal_destinations() - seen:
                    seen.add(dest)
                    queue.append((dest, length + 1))
            self.assertEqual(distances[start[0] * 9 + start[1]], length)

    def test_checkpoints_masks_and_early_policy_roundtrip(self):
        from quoridor_lab.rules import State
        from quoridor_lab.train_phase1 import ActorCritic

        state = State()
        board = torch.from_numpy(state.board_planes()).unsqueeze(0).repeat(2, 1, 1, 1)
        board[1, 7].fill_(0.8)
        mask = torch.from_numpy(state.action_mask()).bool().unsqueeze(0).repeat(2, 1)
        for arch in ("mlp", "cnn32"):
            model = ActorCritic(arch)
            original = model.state_dict()
            before, _ = model(board, mask)
            model.endgame_weights = torch.tensor([32., 32.])
            restored = ActorCritic(arch)
            restored.load_state_dict(model.state_dict())
            after, _ = restored(board, mask)
            torch.testing.assert_close(after[0], before[0])
            self.assertTrue(torch.isneginf(after[~mask]).all())
            self.assertEqual(after[1].argmax().item(), 67)
            after[mask].sum().backward()
            self.assertTrue(torch.isfinite(restored.actor.weight.grad).all())
            restored.load_state_dict(original)
            torch.testing.assert_close(restored(board, mask)[0], before)
