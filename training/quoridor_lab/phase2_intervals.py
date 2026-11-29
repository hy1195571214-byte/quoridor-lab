"""Opening-paired bootstrap intervals for the full Phase 2 Elo differences."""
import gzip
import json

import numpy as np

from .level1_arena import estimate_elo
from .phase1_final_arena import ARENA_SEED


def elo_intervals(matches, replays, *, samples=1000, seed=309471):
    # Draw the same opening (with both colours) across every pairing in each replicate.
    pairs = list(matches)
    by_opening = np.zeros((100, len(pairs), 2), dtype=np.int32)
    for j, pair in enumerate(pairs):
        seats = set()
        with gzip.open(replays[pair], "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                i = row["seed"] - ARENA_SEED
                seat = (i, row["learner_player"])
                if not 0 <= i < 100 or seat[1] not in (1, 2) or seat in seats:
                    raise ValueError("Replay is not a seat-swapped 100-opening match")
                seats.add(seat)
                if row["result"] in ("wins", "losses"):
                    by_opening[i, j, int(row["result"] == "losses")] += 1
        expected = [matches[pair][key] for key in ("wins", "losses")]
        if len(seats) != 200 or by_opening[:, j].sum(0).tolist() != expected:
            raise ValueError(f"Replay and fitted Elo inputs differ for {pair}")
    rng = np.random.default_rng(seed)
    gaps = {"mlp": [], "cnn32": []}
    for _ in range(samples):
        counts = by_opening[rng.integers(100, size=100)].sum(0)
        ratings = estimate_elo({pair: {"wins": int(w), "losses": int(l)}
                                for pair, (w, l) in zip(pairs, counts, strict=True)})
        for arch, values in gaps.items():
            values.append(ratings[f"{arch}-mcts-64"] - ratings[f"{arch}-level5"])
    return {arch: np.percentile(values, [2.5, 97.5]).tolist() for arch, values in gaps.items()}
