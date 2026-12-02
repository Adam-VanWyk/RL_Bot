"""
Test the RLBot bot code against the RocketSim simulator, without Rocket League.

It fakes the RLBot GamePacket from the simulator state every physics tick (120 Hz, like RLBot), runs
src/rl_driver.py on it, and applies the resulting controls. Two checks:
  1. obs     : the bot's observation vs the training observation (CarFrameObs) on the same states.
  2. closed  : play episodes through the bot's code path (obs rebuilt from packets, 8-tick action holding,
               numpy policy) and report goals/touches, to compare with `python -m train.evaluate`.

    python -m train.check_bot --policy src/policy.npz --episodes 50 --opponent chaser --start random
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rlbot import flat  # noqa: E402
from rl_driver import PolicyDriver, build_obs  # noqa: E402
from train.rocketsim_env import RocketLeagueEnv, CarFrameObs  # noqa: E402

DODGE_WINDOW = 1.25


def _v(a):
    return NS(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def fake_player(car, last):
    ph = car.physics
    pitch, yaw, roll = (float(x) for x in ph.euler_angles)
    on_ground = car.on_ground
    if on_ground or car.has_double_jumped or car.has_flipped or not car.has_jumped:
        timeout = -1.0
    else:
        timeout = DODGE_WINDOW - car.air_time_since_jump
        timeout = timeout if timeout > 0 else -1.0
    return NS(
        team=int(car.team_num), boost=float(car.boost_amount),
        air_state=flat.AirState.OnGround if on_ground else flat.AirState.InAir,
        has_jumped=bool(car.has_jumped), has_double_jumped=bool(car.has_double_jumped),
        has_dodged=bool(car.has_flipped), dodge_timeout=timeout, is_supersonic=bool(car.is_supersonic),
        physics=NS(location=_v(ph.position), rotation=NS(pitch=pitch, yaw=yaw, roll=roll),
                   velocity=_v(ph.linear_velocity), angular_velocity=_v(ph.angular_velocity)),
        last_input=NS(jump=bool(last[5]), boost=bool(last[6]), handbrake=bool(last[7])),
    )


def fake_packet(env, last_controls, tick):
    st = env._rlgym.state
    me, opp = st.cars[env._me], st.cars[env._opp]
    ball = st.ball
    return NS(
        players=[fake_player(me, last_controls[0]), fake_player(opp, last_controls[1])],
        balls=[NS(physics=NS(location=_v(ball.position), velocity=_v(ball.linear_velocity)))],
        match_info=NS(seconds_elapsed=tick / 120.0, match_phase=flat.MatchPhase.Active),
    )


def run_episode(env, driver, seed, max_seconds=20.0, obs_log=None):
    env.reset(seed=seed)
    driver.reset()
    engine, lookup = env._rlgym.transition_engine, env._lookup
    last = [np.zeros(8), np.zeros(8)]
    touched = scored = conceded = False
    opp_row = np.zeros(8)
    last_touch = 0
    for tick in range(int(max_seconds * 120)):
        packet = fake_packet(env, last, tick)
        if obs_log is not None and tick % 8 == 0:  # compare with the training observation on the same state
            ref = CarFrameObs()._obs(env._me, env._rlgym.state)
            obs_log.append(np.abs(build_obs(packet, 0, driver._handbrake) - ref))
        mine = driver.step(packet, 0)
        if tick % 8 == 0:
            opp_row = lookup[env._opponent_action()]  # the scripted opponent also decides every 8 ticks
        actions = {env._me: mine[None, :].astype(np.float32), env._opp: opp_row[None, :].astype(np.float32)}
        st = engine.step(actions, env._rlgym.shared_info)
        last = [mine, opp_row]
        touched |= st.cars[env._me].ball_touches > 0
        if st.cars[env._me].ball_touches > 0 or st.cars[env._opp].ball_touches > 0:
            last_touch = tick
        if tick - last_touch >= 8 * 120:  # same 8 s no-touch rule as training/evaluation
            break
        if st.goal_scored:
            scored, conceded = st.scoring_team == 0, st.scoring_team != 0
            break
    return touched, scored, conceded, tick + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="src/policy.npz")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--opponent", default="chaser")
    p.add_argument("--start", default="random")
    p.add_argument("--seed-offset", type=int, default=10_000)
    args = p.parse_args()

    env = RocketLeagueEnv(opponent=args.opponent, start=args.start, obs="relative")
    driver = PolicyDriver(args.policy)
    log, res = [], []
    for ep in range(args.episodes):
        res.append(run_episode(env, driver, args.seed_offset + ep, obs_log=log if ep < 10 else None))
    log = np.array(log)
    print(f"[obs] {len(log)} states compared. max |bot obs - training obs| per feature group:")
    names = ([f"ball_rel_{a}" for a in "xyz"] + [f"ball_relvel_{a}" for a in "xyz"] + [f"ball_vel_{a}" for a in "xyz"] +
             [f"car_vel_{a}" for a in "xyz"] + [f"car_angvel_{a}" for a in "xyz"] + [f"opp_goal_{a}" for a in "xyz"] +
             [f"own_goal_{a}" for a in "xyz"] + [f"fwd_{a}" for a in "xyz"] + [f"up_{a}" for a in "xyz"] +
             [f"car_pos_{a}" for a in "xyz"] + [f"ball_pos_{a}" for a in "xyz"] +
             ["boost", "on_ground", "can_flip", "has_flip", "is_boosting", "supersonic", "handbrake", "has_jumped"] +
             [f"opp_rel_{a}" for a in "xyz"] + [f"opp_relvel_{a}" for a in "xyz"] + ["opp_boost", "opp_on_ground"])
    worst = log.max(axis=0)
    bad = [(n, float(w)) for n, w in zip(names, worst) if w > 1e-3]
    print("      all features match within 1e-3" if not bad else "      features that differ > 1e-3: " +
          ", ".join(f"{n} ({w:.3f}, in {100 * np.mean(log[:, names.index(n)] > 1e-3):.1f}% of states)" for n, w in bad))
    N = len(res)
    print(f"[closed loop] {N} episodes vs {args.opponent}, {args.start} starts, 120 Hz packets, 8-tick action hold")
    print(f"  goals scored {sum(r[1] for r in res)}, conceded {sum(r[2] for r in res)}, "
          f"episodes with touch {sum(r[0] for r in res)}/{N}, mean length {np.mean([r[3] for r in res]) / 8:.0f} agent steps")


if __name__ == "__main__":
    main()
