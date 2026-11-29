"""Load the explicitly configured loopback PPO agents."""
import json
from pathlib import Path
from time import perf_counter

from .opponents import Decision
from .rules import Action


MODEL_SLOTS = {"mlp": "mlp", "cnn": "cnn32"}


def configured_models(training_dir):
    root = Path(training_dir).resolve()
    manifest = root / "local-models.json"
    if not manifest.is_file():
        return {}

    import torch
    from .level1_arena import MAX_PLIES
    from .mcts import FrozenEvaluator, choose, choose_guarded_wall_mcts
    from .train_level1 import sha256
    from .train_phase1 import ActorCritic

    class CheckpointPolicy:
        def __init__(self, name, model, balance, mode, update):
            self.name = name
            self.evaluate = FrozenEvaluator(model, balance)
            self.mode = mode
            self.update = update

        def choose(self, state):
            started = perf_counter()
            simulations = 0
            if len(state.history) >= MAX_PLIES or self.mode == "direct":
                action = self.evaluate(state)[3]
            elif self.mode == "global":
                action, simulations = choose(state, self.evaluate, simulations=64)
            else:
                action, simulations = choose_guarded_wall_mcts(state, self.evaluate, simulations=64)
            return Decision(
                Action.from_id(action), f"local:{self.name}", perf_counter() - started,
                metadata={"model": self.name, "checkpoint_update": self.update, "mode": self.mode,
                          "simulations": simulations},
            )

    slots = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    if not slots or not slots.keys() <= MODEL_SLOTS.keys():
        raise ValueError("Local models must use the mlp or cnn slots")

    torch.set_num_threads(1)
    policies = {}
    for name, entry in slots.items():
        checkpoint = (root / entry["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(root) or sha256(checkpoint) != entry["sha256"]:
            raise ValueError(f"Local {name} checkpoint does not match its configuration")
        mode = entry["mode"]
        if mode not in ("direct", "global", "guarded"):
            raise ValueError(f"Unknown search mode for local {name}: {mode}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        architecture = MODEL_SLOTS[name]
        if saved["config"]["architecture"] != architecture or saved["state"]["update"] != entry["update"]:
            raise ValueError(f"Local {name} checkpoint has the wrong architecture or update")
        model = ActorCritic(architecture)
        model.load_state_dict(saved["model"])
        balance = saved["state"]["hyper"].get("action_family_balance", 0.)
        policies[name] = CheckpointPolicy(name, model, balance, mode, entry["update"])
    return policies
