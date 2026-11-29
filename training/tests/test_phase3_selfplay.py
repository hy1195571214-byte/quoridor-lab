import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from quoridor_lab.fast_observation import fast_action_mask
from quoridor_lab.rules import Action, State


@unittest.skipUnless(torch is not None, "Learning dependencies required")
class SelfPlayTests(unittest.TestCase):
    def test_guided_starts_progress_then_explore_without_revisiting_boards(self):
        from quoridor_lab.phase3_round import route_opening, position_group

        starts = [route_opening(seed, 12) for seed in range(48)]
        self.assertEqual(starts, [route_opening(seed, 12) for seed in range(48)])
        starts = [opening for opening in starts if opening is not None]
        self.assertGreater(len({position_group(o) for o in starts}), 20)
        for opening in starts:
            self.assertEqual(opening[:2], ("e2", "e8"))
            state = State()
            seen = {(state.pawns, state.turn)}
            for move in opening:
                state = state.apply(move)
                key = state.pawns, state.turn
                self.assertNotIn(key, seen)
                self.assertFalse(state.winner)
                seen.add(key)

    def test_cycle_exit_waits_until_third_visit_and_keeps_shortest_safe_exit(self):
        from collections import Counter
        from quoridor_lab.phase3_selfplay import cycle_exit

        def net(state):
            actions = np.flatnonzero(fast_action_mask(state))
            return actions, np.ones(len(actions)), 0., int(actions[0])

        state = State()
        sideways = Action.parse("d1").id
        next_state = state.apply(sideways)
        seen = Counter({(next_state.pawns, next_state.turn): 1})
        self.assertEqual(cycle_exit(state, sideways, seen, net), sideways)
        seen[(next_state.pawns, next_state.turn)] += 1
        self.assertEqual(cycle_exit(state, sideways, seen, net), Action.parse("e2").id)
        for square in state.legal_destinations():
            other = state.apply(Action("move", *square))
            seen[(other.pawns, other.turn)] += 1
        self.assertEqual(cycle_exit(state, sideways, seen, net), sideways)

    def test_both_seats_and_recorded_cycle_exits_get_paired_continuations(self):
        from quoridor_lab.phase3_round import diverse_starts

        def net(state):
            actions = np.flatnonzero(fast_action_mask(state))
            direct = Action.parse("d1" if state.turn == 1 else "d9").id
            return actions, np.ones(len(actions)), 0., direct

        opening = ["e2", "e8", "d2", "d8", "e2", "e8", "d2", "d8", "e2", "e8"]
        moves = opening + ["e3", "d8", "e4", "d7", "e5", "d6", "e6", "d5", "e7", "d4", "e8", "d3", "e9"]
        self.assertEqual(State.from_moves(moves).winner, 1)
        visits = [{"counts": [[Action.parse(move).id, 1]]} for move in moves[len(opening):]]
        visits[0]["cycle_alternative_to"] = Action.parse("d2").id
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cnn32-games"
            folder.mkdir()
            with gzip.open(folder / "game-000.json.gz", "wt") as stream:
                json.dump(dict(winner=1, opening=opening, moves=moves, visits=visits), stream)
            starts, info, pairs = diverse_starts(Path(tmp), 12, set(), [], early_openings=[],
                                                 branch_pairs=True, compare_wall_quality=True, route_net=net)
        self.assertEqual(len(starts), 200)
        self.assertEqual(info["standard_opening_pairs"], 2)
        self.assertEqual(info["replayed_cycle_exits"], 1)
        compared = [(starts[int(i)][-1], starts[int(i)+1][-1]) for i in pairs]
        self.assertEqual(compared[:3], [("d1", "e2"), ("d9", "e8"), ("d2", "e3")])

    def test_tactical_visits_have_fixed_budget_and_can_be_seeded(self):
        from quoridor_lab.mcts import choose_guarded_wall_mcts, search_root
        from quoridor_lab.phase3_selfplay import eligible_actions, guarded_decision

        def evaluate(state):
            actions = np.flatnonzero(fast_action_mask(state))
            return actions, np.full(len(actions), 1 / len(actions)), 0., int(actions[0])

        state = State(pawns=((4, 5), (7, 4)))
        allowed = eligible_actions(state, evaluate(state)[0])
        self.assertIsNotNone(allowed)
        self.assertTrue((allowed >= 81).all())
        for action in allowed:
            child = state.apply(int(action))
            self.assertFalse(any(r == 8 for r,c in child.legal_destinations()))
        roots = [
            search_root(state, evaluate, 64, root_actions=allowed, visit_each=False,
                        noise=(np.random.default_rng(717), .25, 10.))
            for _ in range(2)
        ]
        np.testing.assert_array_equal(roots[0].visits, roots[1].visits)
        self.assertEqual(roots[0].visits.sum(), 64)
        np.testing.assert_array_equal(roots[0].actions, allowed)
        guarded_action, counts = guarded_decision(state, evaluate)
        self.assertEqual((guarded_action, sum(n for _, n in counts)),
                         choose_guarded_wall_mcts(state, evaluate))
        self.assertEqual(sum(n for _, n in counts), 64)
        self.assertTrue(all(action in allowed for action, _ in counts))

        normal = State()
        action, counts = guarded_decision(normal, evaluate)
        self.assertEqual((action, 0), choose_guarded_wall_mcts(normal, evaluate))
        self.assertEqual(counts, [[action, 1]])

    def test_winning_action_takes_priority(self):
        from quoridor_lab.phase3_selfplay import eligible_actions

        state = State(pawns=((1, 5), (7, 4)))
        actions = np.flatnonzero(fast_action_mask(state))
        wins = eligible_actions(state, actions)
        self.assertEqual(wins.tolist(), [5])
        self.assertEqual(state.apply(int(wins[0])).winner, 1)

    def test_branch_preference_follows_the_root_players_win(self):
        from quoridor_lab.phase3_selfplay import branch_preferences

        state = State().apply("e2")
        first, second = map(int, np.flatnonzero(fast_action_mask(state))[:2])
        candidates = {"4": [[first, 48], [second, 16]]}
        openings = [(*state.history, Action.from_id(move).notation) for move in (first, second)]
        games = {4: (openings[0], 1), 5: (openings[1], 2)}
        (_, _, policy), = branch_preferences(candidates, games)
        self.assertAlmostEqual(float(policy[second]), .8125)
        self.assertAlmostEqual(float(policy.sum()), 1.)
        games[4] = openings[0], 2
        self.assertEqual(list(branch_preferences(candidates, games)), [])

        wall = int(np.flatnonzero(fast_action_mask(state)[81:])[0]) + 81
        pair = {"4": {"wall_or_pawn": [wall, second]}}
        wall_opening = (*state.history, Action.from_id(wall).notation)
        games = {4: (wall_opening, 1), 5: (openings[1], 2)}
        (_, _, policy), = branch_preferences(pair, games)
        self.assertAlmostEqual(float(policy[wall]), .125)
        self.assertAlmostEqual(float(policy[second]), .875)

    def test_pawn_choice_learns_the_outcome_instead_of_the_shorter_distance(self):
        from quoridor_lab.phase3_round import shorter_pawn_alternative
        from quoridor_lab.phase3_selfplay import branch_preferences

        root = ("e2", "e8", "d2", "e7", "he2", "e6", "d3", "d6", "d4")
        state = State.from_moves(root)
        chosen, shorter = (Action.parse(move).id for move in ("e6", "d5"))
        self.assertEqual(shorter_pawn_alternative(state, chosen), shorter)
        self.assertIsNone(shorter_pawn_alternative(state, shorter))

        pair = {"0": {"pawn_choice": [chosen, shorter]}}
        games = {0: ((*root, "e6"), state.turn), 1: ((*root, "d5"), 3 - state.turn)}
        (_, _, policy), = branch_preferences(pair, games)
        self.assertAlmostEqual(float(policy[chosen]), .875)
        self.assertAlmostEqual(float(policy[shorter]), .125)

    def test_evaluation_shards_keep_the_same_openings_and_results(self):
        from quoridor_lab.phase3_evaluation import merge_shards, play_match

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pair = "bfs", "level2"
            openings = [("d1", "e8"), ("e2", "d9")]
            full = play_match(pair, openings, {}, folder)
            combined = folder / "combined"
            combined.mkdir()
            shards = {}
            for offset, opening in enumerate(openings):
                shard = folder / str(offset)
                shard.mkdir()
                shards[offset] = play_match(pair, [opening], {}, shard, offset)
                cached = play_match(pair, [opening], {}, shard, offset)
                self.assertEqual(cached, json.loads(json.dumps(shards[offset])))
            merged = merge_shards(pair, openings, shards, combined)
            self.assertEqual(merged["scores"], full["scores"])
            with gzip.open(merged["replay"], "rt") as a, gzip.open(full["replay"], "rt") as b:
                self.assertEqual(a.read(), b.read())

    def test_full_arena_reuses_only_unmodified_openings(self):
        from quoridor_lab.phase3_evaluation import play_match
        from quoridor_lab.selfplay_full_arena import play_arena_shard, replay_rows

        pair = "bfs", "level2"
        previous = [("d1", "e8"), ("e2", "d9"), ("f1", "e8")]
        updated = [previous[0], ("e2", "f9"), previous[2]]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original, control, reused = (folder / name for name in ("original", "control", "reused"))
            for destination in (original, control, reused):
                destination.mkdir()
            old = play_match(pair, previous, {}, original)
            expected = play_match(pair, updated, {}, control)
            hybrid = play_arena_shard(pair, updated, {}, reused, source=old["replay"], retained=(0, 2))
            self.assertEqual(hybrid["scores"], expected["scores"])
            self.assertEqual(replay_rows(hybrid["replay"]), replay_rows(expected["replay"]))
            self.assertEqual([path.name for path in (reused / "replacements").iterdir()], ["001"])

    def test_full_arena_excludes_openings_from_a_prior_fitted_generation(self):
        from quoridor_lab.phase3_round import position_group
        from quoridor_lab.selfplay_full_arena import lineage_overlap
        from quoridor_lab.train_level1 import sha256

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, current = root / "round-37", root / "round-38"
            for folder, moves in ((parent, ("e2", "e8")), (current, ("d1", "e8"))):
                games = folder / "mlp-games"
                games.mkdir(parents=True)
                with gzip.open(games / "game-000.json.gz", "wt") as stream:
                    json.dump({"moves": moves}, stream)
            previous_plan = {"games_per_arch": 1, "models": {"mlp": {
                "checkpoint": str(root.parent / "wall-defense" / "mlp.pt"),
            }}}
            (parent / "plan.json").write_text(json.dumps(previous_plan))
            checkpoint = parent / "mlp-round37.pt"
            checkpoint.write_bytes(b"archive")
            plan = {**previous_plan, "training_sources": {"mlp": {
                "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
            }}}
            seen = position_group(("e2", "e8"))
            unseen = position_group(("e2", "d9"))
            overlap, audit = lineage_overlap(current, plan, {seen, unseen})
            self.assertEqual(overlap, {seen})
            self.assertEqual(audit["rounds"], {"mlp": [38, 37]})
            self.assertEqual(audit["games"], 2)

    def test_training_only_round_advances_safe_sources_without_an_elo_result(self):
        from quoridor_lab.phase3_loop import finish_training_round

        with TemporaryDirectory() as tmp:
            course = Path(tmp)
            output = course / "phase3-selfplay" / "round-37"
            output.mkdir(parents=True)
            models = {"mlp": {"sha256": "mlp-base"}, "cnn32": {"sha256": "cnn-base"}}
            (output / "plan.json").write_text(json.dumps({
                "models": models, "teacher": "guarded", "games_per_arch": 200,
            }))
            for arch, outcomes in (("mlp", {"natural": 200}), ("cnn32", {"natural": 199, "truncated": 1})):
                (output / f"{arch}-round37.pt").write_bytes(arch.encode())
                (output / f"{arch}-training.json").write_text(
                    json.dumps({"source_sha256": models[arch]["sha256"], "outcomes": outcomes})
                )
            historical = {"round": 36, "results": {"mlp": {}}}
            state = {"round": 37, "models": models, "last_completed": historical}
            self.assertEqual(list(finish_training_round(course, output, state, workers=1)), ["mlp"])
            manifest = json.loads((output / "trained.json").read_text())
            self.assertEqual((state["round"], manifest["status"], manifest["games"]), (38, "trained", 400))
            self.assertEqual(state["training_sources"]["mlp"], manifest["candidates"]["mlp"])
            self.assertEqual(state["latest_evaluation"], historical)
            self.assertFalse((output / "results.json").exists())

    def test_training_only_keeps_verified_historical_opponents(self):
        from quoridor_lab.phase3_round import earlier_weights

        with TemporaryDirectory() as tmp:
            course = Path(tmp)
            for number, misses in ((35, 0), (36, 1)):
                folder = course / "phase3-selfplay" / f"round-{number}"
                folder.mkdir(parents=True)
                (folder / f"mlp-round{number}.pt").write_bytes(str(number).encode())
                (folder / "results.json").write_text(json.dumps({"results": {"mlp": {"guarded": {
                    "misses": misses, "illegal": 0, "truncated": 0, "incumbent_wins": 100, "incumbent_games": 200,
                }}}}))
            source = {"sha256": "current"}
            release = {"sha256": "release"}
            self.assertEqual(earlier_weights(course, 50, "mlp", source, release), [release])
            pool = earlier_weights(course, 50, "mlp", source, release, retain_archive=True)
            self.assertEqual(len(pool), 2)
            self.assertEqual(Path(pool[1]["checkpoint"]).name, "mlp-round35.pt")

    def test_opening_groups_merge_transpositions_and_mirrors(self):
        from quoridor_lab.phase3_evaluation import opening_groups

        paths = [(), ("e2", "e8", "e1", "e9"), ("d1", "e8"), ("f1", "e8")]
        self.assertEqual(opening_groups(paths), [[0, 1], [2, 3]])

    def test_replay_holdout_replaces_a_mirrored_intermediate_position(self):
        from quoridor_lab.phase3_round import position_group, replay_holdout

        with TemporaryDirectory() as tmp:
            course = Path(tmp)
            output = course / "phase3-selfplay/round-25"
            folder = output / "mlp-games"
            folder.mkdir(parents=True)
            moves = ("f1", "e8", "f2")
            with gzip.open(folder / "game-000.json.gz", "wt") as output_stream:
                json.dump({"moves": moves}, output_stream)
            proposed = [("d1", "e8"), ("e2", "e8")]
            plan = dict(models={"mlp": {}}, games_per_arch=1, evaluation_openings=proposed)

            clean, audit = replay_holdout(course, output, plan, 25, {})
            self.assertEqual(audit, dict(distinct_openings=2, training_positions=4,
                                         planned_overlap=1, actual_overlap=0))
            self.assertNotIn(position_group(proposed[0]), {position_group(o) for o in clean})
            self.assertEqual(replay_holdout(course, output, plan, 25, {"openings": clean}), (clean, audit))
            with self.assertRaisesRegex(ValueError, "shares positions"):
                replay_holdout(course, output, plan, 25, {"openings": proposed})
            unscheduled = dict(plan, evaluation_openings=[])
            generated, audit = replay_holdout(course, output, unscheduled, 25, {})
            self.assertEqual(len(generated), 100)
            self.assertEqual(audit["actual_overlap"], 0)

    def test_shallow_training_openings_replace_repeated_empty_games(self):
        from quoridor_lab.phase3_round import GAMES, diverse_starts, position_group
        from quoridor_lab.search_demonstrations import make_opening

        seed = 732958
        skipped = position_group(make_opening(seed + 85_000, 4))
        with TemporaryDirectory() as tmp:
            openings, counts, _ = diverse_starts(Path(tmp), seed, set(), [],
                                                  shallow_exclusions={skipped})

        self.assertEqual(len(openings), GAMES)
        self.assertEqual(openings[:4], [()] * 4)
        self.assertEqual(counts["shallow"], 36)
        shallow = {position_group(o) for o in openings[4:40]}
        self.assertEqual(len(shallow), 36)
        self.assertNotIn(skipped, shallow)

    def test_wider_training_openings_keep_the_wall_mix_and_exclude_old_positions(self):
        from quoridor_lab.phase3_round import independent_holdout, position_group

        options = dict(require_walls=True, effective_walls=True, wider_wall_starts=True)
        previous = independent_holdout(245616, 6, [], **options)
        openings = independent_holdout(245616, 6, [previous], **options)
        positions = {position_group(opening) for opening in openings}
        self.assertEqual(len(positions), 6)
        self.assertFalse(positions & {position_group(opening) for opening in previous})
        self.assertEqual([sum(len(move) == 3 for move in opening) for opening in openings], [1, 1, 1, 1, 2, 2])
        for opening in openings:
            state = State()
            for move in opening:
                child = state.apply(move)
                if len(move) == 3:
                    self.assertEqual(child.distance(state.turn), state.distance(state.turn))
                    self.assertGreater(child.distance(3 - state.turn), state.distance(3 - state.turn))
                state = child
