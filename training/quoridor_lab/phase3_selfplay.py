"""Play and distill reproducible rounds of safeguarded MCTS self-play."""
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import az_search
from .fast_observation import fast_action_mask
from .goal_defense import eligible_actions
from .level1_arena import MAX_PLIES, balance_action_families
from .mcts import FrozenEvaluator, choose_guarded_wall_mcts, search_root
from .rules import Action, State
from .train_phase1 import ActorCritic, save
from .train_level1 import sha256

SIMULATIONS = 64
EXPLORATION_PLIES = 12
EPOCHS = 5
BATCH_SIZE = 256
LEARNING_RATE = 1e-4


def replay_dir(output):
    location = output / "replay-storage.json"
    if not location.exists():
        return output
    directory = Path(json.loads(location.read_text(encoding="utf-8"))["directory"])
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError(f"Self-play replay directory is unavailable: {directory}")
    return directory


@lru_cache(maxsize=4)
def model_at(architecture, checkpoint, digest):
    checkpoint = Path(checkpoint)
    native = replay_dir(checkpoint.parent) / checkpoint.name
    if native.is_file():
        checkpoint = native
    if sha256(checkpoint) != digest:
        raise ValueError("The self-play checkpoint changed")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["config"]["architecture"] != architecture:
        raise ValueError("Wrong self-play architecture")
    model = ActorCritic(architecture)
    model.load_state_dict(saved["model"])
    balance = saved["state"]["hyper"].get("action_family_balance", 0.)
    return model.eval(), saved, balance


@lru_cache(maxsize=4)
def selfplay_net(architecture, checkpoint, digest):
    model, _, balance = model_at(architecture, checkpoint, digest)
    return FrozenEvaluator(model, balance, cache_size=8000)


def search_decision(state, net, allowed, rng, *, visit_each):
    root = search_root(state, net, SIMULATIONS, root_actions=allowed, visit_each=visit_each,
                       noise=(rng, .25, 10.) if rng is not None else None)
    assert root.total == SIMULATIONS
    if rng is not None:
        choice = int(rng.choice(len(root.visits), p=root.visits / root.total))
    else:
        tied = np.flatnonzero(root.visits == root.visits.max())
        choice = int(tied[root.prior[tied].argmax()])
    counts = [[int(a), int(n)] for a, n in zip(root.actions, root.visits, strict=True) if n]
    return int(root.actions[choice]), counts


def guarded_decision(state, net, rng=None):
    counts = None

    def capture(position, evaluate, *, simulations, root_actions):
        nonlocal counts
        move, counts = search_decision(position, evaluate, root_actions, rng, visit_each=True)
        return move, min(simulations, SIMULATIONS)

    move, _ = choose_guarded_wall_mcts(state, net, simulations=SIMULATIONS, search=capture)
    return move, counts if counts is not None else [[move, 1]]


def cycle_exit(state, move, seen, net):
    """On a third visit, try a safe pawn destination not yet visited in this game."""
    child = state.apply(move)
    if seen[(child.pawns, child.turn)] < 2:
        return move
    actions, priors, _, _ = net(state)
    options = []
    for action, prior in zip(actions, priors, strict=True):
        if action >= 81:
            continue
        other = state.apply(int(action))
        if seen[(other.pawns, other.turn)] or any(
                r == 8 * (other.turn - 1) for r, _ in other.legal_destinations()):
            continue
        options.append((other.distance(state.turn), -float(prior), int(action)))
    return min(options)[2] if options else move


def play(architecture, checkpoint, digest, index, opening, dest, teacher="global", branch_seed=None,
         opponent=None, *, route_guidance=False, seed_offset=0):
    opponent_digest = opponent["sha256"] if opponent else None
    learner = opponent["learner_player"] if opponent else None
    output = dest / f"game-{index:03d}.json.gz"
    if output.is_file():
        with gzip.open(output, "rt", encoding="utf-8") as stream:
            game = json.load(stream)
        if (game["index"] != index or game["opening"] != list(opening)
                or game.get("teacher", "global") != teacher or game.get("branch_seed") != branch_seed
                or game.get("opponent_sha256") != opponent_digest or game.get("learner_player") != learner
                or game.get("route_guidance", False) != route_guidance
                or game.get("seed_offset", 0) != seed_offset
                or (teacher == az_search.MODE and game["source_sha256"] != digest)):
            raise ValueError("Saved self-play game has the wrong schedule")
        return game["winner"], len(game["visits"])
    source = selfplay_net(architecture, checkpoint, digest)
    players = {1: source, 2: source}
    if opponent:
        if teacher != "guarded" or learner not in (1, 2) or branch_seed is None:
            raise ValueError("A guarded opponent requires a paired branch and a legal learner seat")
        players[3 - learner] = selfplay_net(architecture, opponent["checkpoint"], opponent_digest)
    game_seed = branch_seed if branch_seed is not None else (index // 2) * 2
    if teacher == az_search.MODE and branch_seed is None:
        game_seed = 2 * index
    streams = [np.random.default_rng(74381000 + seed_offset + game_seed + i) for i in range(2)]
    if branch_seed is None and index % 2:
        streams.reverse()
    state = State.from_moves(opening)
    records = []
    seen = Counter()
    if teacher == az_search.MODE:
        state, seen = az_search.opening_history(opening)
    exits = 0
    while not state.winner and len(state.history) < MAX_PLIES:
        repeated_move = None
        net = players[state.turn]
        actions = net(state)[0]
        allowed = eligible_actions(state, actions)
        rng = streams[state.turn - 1] if len(records) < EXPLORATION_PLIES else None
        if teacher == az_search.MODE:
            move, counts, search_info = az_search.decide(state, net, seen, streams[state.turn - 1])
        elif teacher == "guarded":
            move, counts = guarded_decision(state, net, rng)
            if route_guidance:
                seen[(state.pawns, state.turn)] += 1
                if move >= 81:
                    # Wall placements are irreversible, so all following boards are new.
                    seen.clear()
                elif allowed is None and (learner is None or learner == state.turn):
                    alternate = cycle_exit(state, move, seen, net)
                    if alternate != move:
                        repeated_move = move
                        move, counts = alternate, [[alternate, 1]]
                        exits += 1
        else:
            move, counts = search_decision(state, net, allowed, rng, visit_each=False)
        if allowed is not None and move not in allowed:
            raise ValueError("Self-play ignored the immediate goal rule")
        legal = np.zeros(209, dtype=np.uint8)
        legal[actions] = 1
        records.append({
            "legal": np.packbits(legal).tobytes().hex(),
            "counts": counts,
        })
        if repeated_move is not None:
            records[-1]["cycle_alternative_to"] = repeated_move
        state = state.apply(move)
        if teacher == az_search.MODE:
            key = az_search.board_key(state)
            records[-1].update(search_info, third_visit=seen[key] >= 2)
            seen[key] += 1
    game = dict(index=index, opening=opening, moves=state.history, winner=state.winner, visits=records)
    if teacher == az_search.MODE:
        game.update(source_sha256=digest, seed_offset=seed_offset)
    if teacher != "global":
        game["teacher"] = teacher
    if route_guidance:
        game.update(route_guidance=True, cycle_exits=exits)
    if branch_seed is not None:
        game["branch_seed"] = branch_seed
    if opponent:
        game.update(opponent_sha256=opponent_digest, learner_player=learner)
    temp = output.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        json.dump(game, stream, separators=(",", ":"))
    temp.replace(output)
    return state.winner, len(records)


def branch_preferences(pairs, games):
    """Use a paired result to supervise only the choice before the two continuations."""
    for key, counts in pairs.items():
        index = int(key)
        (first, first_winner), (second, second_winner) = games[index], games[index + 1]
        if isinstance(counts, dict):
            kind, = counts
            choices = counts[kind]
            prior_weights = [(action, .5) for action in choices]
            families = {"wall_or_pawn": (True, False), "wall_quality": (True, True),
                        "pawn_choice": (False, False)}
            if tuple(action >= 81 for action in choices) != families.get(kind):
                raise ValueError("Invalid paired branch action families")
        else:
            prior_weights = [(action, visits / SIMULATIONS) for action, visits in counts]
            choices = [a for a, _ in counts[:2]]
        if first[:-1] != second[:-1] or [Action.parse(o[-1]).id for o in (first, second)] != choices:
            raise ValueError("Branch alternatives do not share the scheduled root")
        state = State.from_moves(first[:-1])
        legal = fast_action_mask(state).astype(bool)
        prior = np.zeros(209, dtype=np.float32)
        for action, weight in prior_weights:
            if not legal[action] or weight <= 0 or prior[action]:
                raise ValueError("Branch preferences contain invalid weights")
            prior[action] = weight
        allowed = eligible_actions(state, np.flatnonzero(legal))
        if prior.sum() != 1. or (allowed is not None and
                                 not np.isin(np.flatnonzero(prior), allowed).all()):
            raise ValueError("Branch root violated the guarded schedule")
        if not first_winner or not second_winner or first_winner == second_winner:
            continue
        preferred = choices[0 if first_winner == state.turn else 1]
        policy = prior * .25
        policy[preferred] += .75
        yield state.board_planes(MAX_PLIES), legal, policy


def samples_from_replays(folder, count, teacher="global", *, conservative=False, branch_pairs=None,
                         opponents=None):
    boards, masks, policies, targets, weights, value_weights = [], [], [], [], [], []
    outcomes = Counter()
    trajectories = set()
    games = {}
    participants = {}
    for index in range(count):
        with gzip.open(folder / f"game-{index:03d}.json.gz", "rt", encoding="utf-8") as stream:
            game = json.load(stream)
        if game.get("teacher", "global") != teacher:
            raise ValueError("Self-play used the wrong teacher")
        learner = game.get("learner_player")
        opponent_digest = game.get("opponent_sha256")
        if (learner is None) != (opponent_digest is None) or learner not in (None, 1, 2):
            raise ValueError("Self-play has invalid participant metadata")
        if opponents is not None:
            expected = opponents.get(str(index), {})
            if (learner, opponent_digest) != (expected.get("learner_player"), expected.get("sha256")):
                raise ValueError("Self-play replay has the wrong opponent or learner seat")
        opening = game["opening"]
        moves = game["moves"]
        if moves[:len(opening)] != opening:
            raise ValueError("Self-play replay does not begin with its opening")
        state = State.from_moves(opening)
        winner = game["winner"]
        games[index] = opening, winner
        participants[index] = learner, opponent_digest
        outcomes["natural" if winner else "truncated"] += 1
        trajectory = tuple(moves), learner
        include = winner and (not conservative or trajectory not in trajectories)
        if include:
            trajectories.add(trajectory)
        first_search = {}
        for move, record in zip(moves[len(opening):], game["visits"], strict=True):
            legal = fast_action_mask(state).astype(bool)
            saved_mask = np.unpackbits(np.frombuffer(bytes.fromhex(record["legal"]), dtype=np.uint8))[:209]
            if not np.array_equal(saved_mask, legal):
                raise ValueError("Self-play replay has an inconsistent legal mask")
            policy = np.zeros(209, dtype=np.float32)
            for action, visits in record["counts"]:
                if not legal[action] or visits <= 0 or policy[action]:
                    raise ValueError("Self-play has invalid visit counts")
                policy[action] = visits
            visits = policy.sum()
            allowed_visits = (1, SIMULATIONS) if teacher in ("guarded", az_search.MODE) else (SIMULATIONS,)
            if visits not in allowed_visits or policy[Action.parse(move).id] <= 0:
                raise ValueError("Played action has no visits or simulation count changed")
            allowed = eligible_actions(state, np.flatnonzero(legal))
            if allowed is not None and not np.isin(np.flatnonzero(policy), allowed).all():
                raise ValueError("Self-play visits include a move that loses immediately")
            if include and (learner is None or state.turn == learner):
                boards.append(state.board_planes(MAX_PLIES))
                masks.append(legal)
                policies.append(policy / visits)
                targets.append(1. if state.turn == winner else -1.)
                weights.append(.2 if conservative and visits == 1 and allowed is None else 1.)
                value_weights.append(1.)
                if teacher == az_search.MODE:
                    weights[-1] = 0.
                    if visits == SIMULATIONS:
                        key = az_search.board_key(state)
                        if key in first_search:
                            policies[first_search[key]] += policy / visits
                        else:
                            first_search[key] = len(weights) - 1
                            weights[-1] = 1.
            state = state.apply(move)
        if state.winner != winner or (not winner and len(state.history) != MAX_PLIES):
            raise ValueError("Self-play result does not match the rules")
        for index_in_batch in first_search.values():
            policies[index_in_batch] /= policies[index_in_batch].sum()
    if not targets:
        raise ValueError("No natural finishes available for training")
    for key in branch_pairs or {}:
        index = int(key)
        if participants[index] != participants[index + 1]:
            raise ValueError("Compared continuations did not use equivalent participants")
        learner, _ = participants[index]
        if learner is not None and learner != State.from_moves(games[index][0][:-1]).turn:
            raise ValueError("The branch preference must target the learner's action")
    preferred_roots = 0
    for board, legal, policy in branch_preferences(branch_pairs or {}, games):
        boards.append(board)
        masks.append(legal)
        policies.append(policy)
        targets.append(0.)
        weights.append(8.)
        value_weights.append(0.)
        preferred_roots += 1
    tensors = [torch.from_numpy(np.stack(rows)) for rows in (boards, masks, policies)]
    return (*tensors, torch.tensor(targets, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32), torch.tensor(value_weights, dtype=torch.float32)
            ), dict(outcomes), len(trajectories), preferred_roots


def fit(architecture, checkpoint, digest, replay_dir, count, output, device="cpu", *, teacher="global",
        conservative=False, preserve_direct_policy=False, branch_pairs=None, opponents=None):
    _, saved, balance = model_at(architecture, checkpoint, digest)
    model = ActorCritic(architecture)
    model.load_state_dict(saved["model"])
    model.to(device)
    data, outcomes, trajectories, preferred_roots = samples_from_replays(
        replay_dir, count, teacher, conservative=conservative, branch_pairs=branch_pairs, opponents=opponents)
    direct_samples = 0
    if preserve_direct_policy:
        direct_ids = torch.nonzero(data[-2] < 1, as_tuple=True)[0]
        direct_samples = len(direct_ids)
        model.eval()
        with torch.inference_mode():
            for ids in direct_ids.split(BATCH_SIZE):
                if not len(ids):
                    continue
                boards, masks = (tensor[ids].to(device) for tensor in data[:2])
                logits, _ = model(boards, masks)
                logits = balance_action_families(logits, masks, balance)
                data[2][ids] = logits.softmax(dim=1).cpu()
    model.train()
    learning_rate = LEARNING_RATE * (.25 if conservative else 1.)
    value_weight = .25 if conservative else 1.
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(817314)
    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        data = tuple(part.to(device) for part in data)
    history = []
    for _ in range(EPOCHS):
        sums = np.zeros(2)
        pending_losses = []
        indices = torch.randperm(len(data[0]), generator=rng)
        if on_cuda:
            indices = indices.to(device)
        for ids in indices.split(BATCH_SIZE):
            if on_cuda:
                boards, masks, targets, value, weights, value_weights = (part[ids] for part in data)
            else:
                boards, masks, targets, value, weights, value_weights = (part[ids].to(device) for part in data)
            logits, prediction = model(boards, masks)
            logits = balance_action_families(logits, masks, balance)
            log_probs = F.log_softmax(logits.masked_fill(~masks, -1.e9), dim=1)
            policy_loss = -((targets * log_probs).sum(1) * weights).mean()
            value_loss = ((prediction - value).square() * value_weights).sum() / value_weights.sum().clamp_min(1)
            optimizer.zero_grad()
            (policy_loss + value_weight * value_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if on_cuda:
                pending_losses.append((policy_loss.detach(), value_loss.detach(), len(ids)))
            else:
                sums += np.array([policy_loss.item(), value_loss.item()]) * len(ids)
        if pending_losses:
            packed = torch.stack([loss for policy, value, _ in pending_losses for loss in (policy, value)])
            batch_losses = packed.view(-1, 2).cpu().numpy().astype(np.float64)
            for loss, (_, _, batch_size) in zip(batch_losses, pending_losses, strict=True):
                sums += loss * batch_size
        history.append((sums / len(data[0])).tolist())
    evidence = dict(samples=len(data[0]), outcomes=outcomes, losses=history, source_sha256=digest, device=device)
    if conservative:
        evidence.update(trajectories=trajectories, learning_rate=learning_rate, value_weight=value_weight)
    if preserve_direct_policy:
        evidence["direct_policy_samples"] = direct_samples
    if branch_pairs is not None:
        evidence.update(branch_pairs=len(branch_pairs), preferred_roots=preferred_roots)
    if opponents is not None:
        evidence["games_against_earlier_weights"] = len(opponents)
    state = dict(update=1, hyper={"action_family_balance":balance}, phase3=evidence)
    config = dict(architecture=architecture, source_update=saved["state"]["update"], phase="alpha-zero")
    save(output, model=model.cpu().state_dict(), state=state, config=config)
    return evidence
