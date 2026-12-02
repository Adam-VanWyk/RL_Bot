"""
Export a trained PPO policy to a small .npz file that the RLBot bot runs with numpy only
(no PyTorch / stable-baselines3 needed on the machine that has Rocket League).

    python -m train.export_policy --model runs/e12_chaser_mixed/final_model.zip --out src/policy.npz
"""
import argparse

import numpy as np
from stable_baselines3 import PPO
from rlgym.rocket_league.action_parsers import LookupTableAction

from train.rocketsim_env import TICK_SKIP


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="src/policy.npz")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    pol = model.policy
    layers = [m for m in pol.mlp_extractor.policy_net if hasattr(m, "weight")]
    acts = {type(m).__name__ for m in pol.mlp_extractor.policy_net if not hasattr(m, "weight")}
    assert acts == {"Tanh"}, f"exporter only supports Tanh activations, got {acts}"

    arrays = {}
    for i, lin in enumerate(layers):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float64)  # (out, in)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
    arrays["w_out"] = pol.action_net.weight.detach().cpu().numpy().astype(np.float64)
    arrays["b_out"] = pol.action_net.bias.detach().cpu().numpy().astype(np.float64)
    arrays["lookup"] = LookupTableAction.make_lookup_table().astype(np.float64)  # (90, 8)
    arrays["obs_dim"] = np.array(model.observation_space.shape[0])
    arrays["tick_skip"] = np.array(TICK_SKIP)
    np.savez(args.out, **arrays)
    print(f"saved {args.out}: obs_dim={int(arrays['obs_dim'])}, hidden layers={len(layers)}, actions={arrays['w_out'].shape[0]}")


if __name__ == "__main__":
    main()
