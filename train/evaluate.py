"""
Evaluate a trained model against a scripted opponent.
    python -m train.evaluate --model runs/e3_baseline/final_model.zip --episodes 100 --opponent chaser

Prints goals scored/conceded, touch rate, episode length, how episodes ended, and the mean
(weighted) reward contributed by each reward term per episode. Use --seed-offset to evaluate on
a different set of kickoffs, and --stochastic to sample actions instead of taking the argmax.
"""
import argparse
from collections import Counter, defaultdict

import numpy as np
from stable_baselines3 import PPO

from train.rocketsim_env import OPPONENTS, RocketLeagueEnv

END_REASONS = ["goal_for", "goal_against", "timeout", "no_touch_timeout"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--opponent", default="noop", choices=list(OPPONENTS))
    p.add_argument("--start", default="kickoff", choices=["kickoff", "random", "mixed"], help="episode start states")
    p.add_argument("--obs", default="default", choices=["default", "relative"],
                   help="must match how the model was trained")
    p.add_argument("--seed-offset", type=int, default=10_000, help="episode i uses seed seed_offset + i")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of using the argmax")
    args = p.parse_args()

    env = RocketLeagueEnv(opponent=args.opponent, start=args.start, obs=args.obs)
    model = PPO.load(args.model, device="cpu")

    scored = conceded = touched = 0
    lengths, returns = [], []
    ends = Counter()
    term_sums = defaultdict(float)  # per-term reward, summed over all episodes
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed_offset + ep)
        n, touch, ep_return = 0, False, 0.0
        while True:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, reward, term, trunc, info = env.step(int(action))
            n += 1
            ep_return += reward
            touch = touch or info["touched"]
            for name, value in info["reward_terms"].items():
                term_sums[name] += value
            if term or trunc:
                scored += int(info["goal_for"])
                conceded += int(info["goal_against"])
                ends[info["end_reason"]] += 1
                break
        touched += int(touch)
        lengths.append(n)
        returns.append(ep_return)
    env.close()

    N = args.episodes
    mode = "stochastic" if args.stochastic else "deterministic"
    print(f"{N} episodes vs {args.opponent} opponent, {args.start} starts, {args.obs} obs ({mode} policy, seeds {args.seed_offset}..{args.seed_offset + N - 1})")
    print(f"goals scored: {scored}, goals conceded: {conceded}")
    print(f"episodes with a ball touch: {touched}/{N}")
    print(f"mean episode length: {np.mean(lengths):.0f} agent steps (~{np.mean(lengths) * 8 / 120:.1f} s)")
    print(f"mean return: {np.mean(returns):.2f}")
    print("episode end reasons:")
    for reason in END_REASONS + sorted(set(ends) - set(END_REASONS)):
        print(f"  {reason:<18}{ends.get(reason, 0):>5}  ({100 * ends.get(reason, 0) / N:.0f}%)")
    print("mean reward per episode by term (weights already applied):")
    for name, total in term_sums.items():
        print(f"  {name:<18}{total / N:>8.2f}")


if __name__ == "__main__":
    main()
