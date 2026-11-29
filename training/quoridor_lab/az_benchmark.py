"""Score restart checkpoints against the thirteen frozen Level Arena opponents."""
import fcntl
from pathlib import Path

from .az_search import MODE
from .level1_arena import model_elo
from .phase1_monitor import read_json
from .phase3_round import independent_holdout, position_group
from .selfplay_full_arena import collect, lineage_overlap
from .train_level1 import sha256
from .training_monitor import atomic_json


INTERVAL = 50
OPENINGS = 16
ARCHS = ("mlp", "cnn32")
OPPONENTS = tuple(f"{arch}-level{i}" for i in range(1, 6) for arch in ARCHS) + ("level1", "level2", "level3")


def build_plan(course, out, number):
    reference = course / "wall-defense/selfplay-full-arena/round-35"
    digest = sha256(reference / "results.json")
    if digest != read_json(reference / "verified.json").get("results_sha256"):
        raise ValueError("Frozen reference Elo results changed")
    roster = read_json(reference / "plan.json")["entrants"]
    ratings = dict(read_json(reference / "results.json")["ratings"])
    entrants = {name: roster[name] for name in OPPONENTS}
    receipt = read_json(out / "trained.json")
    if receipt.get("round") != number or receipt.get("status") != "trained":
        raise ValueError("Benchmark requires the completed round checkpoints")
    for arch in ARCHS:
        entry = receipt["candidates"][arch]
        if entry["mode"] != MODE or entry["update"] != number:
            raise ValueError("Benchmark candidate does not match the completed round")
        entrants[arch] = dict(**entry, arch=arch)
    # Start with the same pool each time. Replace any positions seen by either candidate.
    pool = []
    for walls in (1, 2, 3):
        pool.extend(independent_holdout(806511 + walls, 32, [], wall_count=walls))
    interleaved = [o for group in zip(pool[:32], pool[32:64], pool[64:], strict=True) for o in group]
    affected, audit = lineage_overlap(out, read_json(out / "plan.json"), {position_group(o) for o in pool})
    openings = [o for o in interleaved if position_group(o) not in affected][:OPENINGS]
    if len(openings) < OPENINGS:
        # Longer histories and four walls give extra coverage as the lineage grows.
        extra = independent_holdout(806515 + number, 64, [], wall_count=4, wider_wall_starts=True)
        blocked, _ = lineage_overlap(out, read_json(out / "plan.json"), {position_group(o) for o in extra})
        openings += [o for o in extra if position_group(o) not in blocked][:OPENINGS-len(openings)]
    if len(openings) != OPENINGS:
        raise ValueError("Not enough independent Level benchmark positions")
    return dict(round=number, entrants=entrants, openings=openings, lineage=audit,
                reference_sha256=digest, ratings={name: ratings[name] for name in OPPONENTS},
                new_pairs=[[arch, name] for arch in ARCHS for name in OPPONENTS])


def publish(course, number, completed, total, result=None):
    with (course / ".course.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = read_json(course / "course.json")
        board = report.setdefault("az_benchmark", {"history": []})
        board.update(round=number, status="completed" if result else "running",
                     completed_pairs=completed, total_pairs=total)
        if result:
            history = {row["round"]: row for row in board["history"]}
            history[number] = result
            board["history"] = [history[n] for n in sorted(history, reverse=True)]
        atomic_json(course / "course.json", report)


def summarize(number, plan, matches):
    by_pair = {tuple(match["pair"]): match for match in matches}
    expected = {tuple(pair) for pair in plan["new_pairs"]}
    if set(by_pair) != expected or len(matches) != len(expected):
        raise ValueError("Incomplete or duplicate benchmark pairing")
    rows = {}
    for arch in ARCHS:
        scores = {}
        misses = chances = truncated = 0
        for name in OPPONENTS:
            match = by_pair[arch, name]
            score = match["scores"]
            if score["games"] != 2 * len(plan["openings"]) or score["illegal"]:
                raise ValueError("Invalid benchmark result")
            scores[name] = {k: score[k] for k in ("wins", "losses", "truncated", "games")}
            misses += match["defense"][arch]["misses"]
            chances += match["defense"][arch]["opportunities"]
            truncated += score["truncated"]
        rows[arch] = dict(elo=model_elo(scores, plan["ratings"]), opponents=scores,
                          misses=misses, opportunities=chances, truncated=truncated)
    return dict(round=number, models=rows, games=sum(m["scores"]["games"] for m in matches))


def run(course, out, number, workers):
    folder = out / "level-elo"
    folder.mkdir(exist_ok=True)
    plan = read_json(folder / "plan.json")
    if not plan:
        plan = build_plan(course, out, number)
        atomic_json(folder / "plan.json", plan)
    receipt = read_json(out / "trained.json")
    for name, entry in plan["entrants"].items():
        if "checkpoint" in entry and sha256(Path(entry["checkpoint"])) != entry["sha256"]:
            raise ValueError(f"Benchmark checkpoint changed for {name}")
        if name in ARCHS and entry["sha256"] != receipt["candidates"][name]["sha256"]:
            raise ValueError("Benchmark plan has a different candidate")
    total = len(plan["new_pairs"])
    publish(course, number, 0, total)
    matches = []

    def record(match):
        matches.append(match)
        publish(course, number, len(matches), total)

    collect(folder, plan, workers, record)
    result = summarize(number, plan, matches)
    atomic_json(folder / "results.json", result)
    publish(course, number, total, total, result)
