import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Install the learning extra for AlphaZero benchmark tests")

from quoridor_lab.az_benchmark import ARCHS, INTERVAL, OPENINGS, OPPONENTS, summarize


class FixedOpponentEloTests(unittest.TestCase):
    def setUp(self):
        pairs = [[arch, other] for arch in ARCHS for other in OPPONENTS]
        self.plan = dict(openings=[()] * OPENINGS, new_pairs=pairs,
                         ratings={other: 1500. for other in OPPONENTS})
        self.matches = [dict(pair=pair, scores=dict(games=32, wins=15, losses=15, truncated=2, illegal=0),
                             defense={pair[0]: dict(misses=0, opportunities=4)}) for pair in pairs]

    def test_equal_scores_stay_on_the_fixed_scale(self):
        self.assertEqual(INTERVAL, 50)
        result = summarize(50, self.plan, self.matches)
        self.assertEqual(result["games"], 832)
        for row in result["models"].values():
            self.assertEqual(row["elo"], 1500.)
            self.assertEqual(row["truncated"], 26)
            self.assertEqual(len(row["opponents"]), 13)

    def test_missing_or_repeated_match_cannot_publish(self):
        for matches in (self.matches[:-1], self.matches + self.matches[:1]):
            with self.assertRaises(ValueError):
                summarize(50, self.plan, matches)
