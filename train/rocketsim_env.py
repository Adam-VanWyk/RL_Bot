"""
Single-agent Gymnasium wrapper around RLGym v2 + RocketSim (headless, no Rocket League needed).

The learning agent is the blue car in a 1v1. The orange car is controlled by a simple
scripted opponent: "noop" (does nothing), "random", "chaser" (drives at the ball and recovers when
flipped onto its roof), or "chaser_v1" (the original chaser, which never recovers from its roof).
"""
import random
from typing import Any, Dict, List, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rlgym.api import RLGym, RewardFunction, ObsBuilder
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.api import GameState
from rlgym.api import StateMutator
from rlgym.rocket_league.common_values import ORANGE_GOAL_BACK, BLUE_TEAM, BALL_RESTING_HEIGHT
from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition, TimeoutCondition, AnyCondition
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import GoalReward, TouchReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

OPPONENTS = ("noop", "random", "chaser", "chaser_v1")
START_MODES = ("kickoff", "random", "mixed")
OBS_MODES = ("default", "relative")
TICK_SKIP = 8  # physics runs at 120 Hz, so the agent acts 15 times per game second


# ---------------------------------------------------------------- start states
class RandomStartMutator(StateMutator[GameState]):
    """Random ball and car placement on the ground (cars face a random direction, random boost,
    ball gets a random slow roll). Uses Python's global `random`, which reset() seeds, so
    evaluation with a fixed seed sees the same starts every time."""

    X_MAX, Y_MAX = 3500.0, 4500.0   # keeps everything away from walls and out of the goal mouths
    MIN_SEPARATION = 400.0

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        ball_xy = np.array([random.uniform(-self.X_MAX, self.X_MAX), random.uniform(-self.Y_MAX, self.Y_MAX)])
        state.ball.position = np.array([ball_xy[0], ball_xy[1], BALL_RESTING_HEIGHT], dtype=np.float32)
        speed, heading = random.uniform(0, 1000), random.uniform(-np.pi, np.pi)
        state.ball.linear_velocity = np.array([speed * np.cos(heading), speed * np.sin(heading), 0], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        taken = [ball_xy]
        for car in state.cars.values():
            while True:  # rejection-sample a spot clear of the ball and other cars
                xy = np.array([random.uniform(-self.X_MAX, self.X_MAX), random.uniform(-self.Y_MAX, self.Y_MAX)])
                if all(np.linalg.norm(xy - t) > self.MIN_SEPARATION for t in taken):
                    break
            taken.append(xy)
            car.physics.position = np.array([xy[0], xy[1], 17], dtype=np.float32)
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.physics.euler_angles = np.array([0, random.uniform(-np.pi, np.pi), 0], dtype=np.float32)
            car.boost_amount = random.uniform(0, 100)


class MixedStartMutator(StateMutator[GameState]):
    """Each episode is a normal kickoff with probability p_kickoff, otherwise a random start."""

    def __init__(self, p_kickoff: float = 0.5):
        self.p_kickoff = p_kickoff
        self.kickoff, self.random_start = KickoffMutator(), RandomStartMutator()

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        (self.kickoff if random.random() < self.p_kickoff else self.random_start).apply(state, shared_info)


def make_start_mutator(mode: str) -> StateMutator:
    return {"kickoff": KickoffMutator, "random": RandomStartMutator, "mixed": MixedStartMutator}[mode]()


# ---------------------------------------------------------------- observations
class CarFrameObs(ObsBuilder[Any, GameState, np.ndarray, Any]):
    """Observation expressed in the controlled car's own frame (forward / left / up).

    The default RLGym observation is in world coordinates with Euler angles, so the network has to
    compute "where is the ball relative to where I'm facing" itself, through a yaw angle that wraps
    at +-pi. Here that relationship is given directly: ball, goals and opponent as car-frame vectors,
    car orientation as unit vectors (no wrap-around), plus a few world-frame values for field position.
    Only valid for the blue (non-inverted) car, which is always the learning agent."""

    POS, VEL, ANG = 5000.0, 2300.0, 5.5

    def get_obs_space(self, agent):
        return "real", 49

    def reset(self, agents, initial_state, shared_info) -> None:
        pass

    def build_obs(self, agents, state, shared_info) -> Dict[Any, np.ndarray]:
        return {a: self._obs(a, state) for a in agents}

    def _obs(self, agent, state) -> np.ndarray:
        car = state.cars[agent]
        ph = car.physics
        R = np.stack([ph.forward, ph.left, ph.up])  # rows: car axes in world coordinates

        def local(v):  # world vector -> car frame
            return R @ np.asarray(v, dtype=np.float64)

        ball = state.ball
        own_goal = np.array([0.0, -5120.0, 321.0])
        opp_goal = np.array([0.0, 5120.0, 321.0])
        parts = [
            local(ball.position - ph.position) / self.POS,
            local(ball.linear_velocity - ph.linear_velocity) / self.VEL,
            local(ball.linear_velocity) / 6000.0,
            local(ph.linear_velocity) / self.VEL,
            local(ph.angular_velocity) / self.ANG,
            local(opp_goal - ph.position) / self.POS,
            local(own_goal - ph.position) / self.POS,
            ph.forward, ph.up,
            ph.position / np.array([4096.0, 5120.0, 2044.0]),
            ball.position / np.array([4096.0, 5120.0, 2044.0]),
            [car.boost_amount / 100.0, float(car.on_ground), float(car.can_flip), float(car.has_flip),
             float(car.is_boosting), float(car.is_supersonic), float(car.handbrake), float(car.has_jumped)],
        ]
        for other, oc in state.cars.items():
            if other == agent:
                continue
            parts += [local(oc.physics.position - ph.position) / self.POS,
                      local(oc.physics.linear_velocity - ph.linear_velocity) / self.VEL,
                      [oc.boost_amount / 100.0, float(oc.on_ground)]]
        return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])


# ---------------------------------------------------------------- reward shaping
class BallToGoalVelocityReward(RewardFunction[Any, GameState, float]):
    """Reward for ball velocity pointed at the opponent's goal (normalized to about [-1, 1])."""

    def reset(self, agents, initial_state, shared_info) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> Dict[Any, float]:
        out = {}
        for agent in agents:
            car = state.cars[agent]
            goal = np.array(ORANGE_GOAL_BACK if car.team_num == BLUE_TEAM else (0, -ORANGE_GOAL_BACK[1], ORANGE_GOAL_BACK[2]))
            direction = goal - state.ball.position
            direction /= np.linalg.norm(direction) + 1e-6
            out[agent] = float(np.dot(state.ball.linear_velocity, direction) / 6000.0)
        return out


class SpeedTowardBallReward(RewardFunction[Any, GameState, float]):
    """Small reward for driving toward the ball, so the agent discovers touching it."""

    def reset(self, agents, initial_state, shared_info) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> Dict[Any, float]:
        out = {}
        for agent in agents:
            car = state.cars[agent].physics
            to_ball = state.ball.position - car.position
            to_ball /= np.linalg.norm(to_ball) + 1e-6
            out[agent] = float(max(0.0, np.dot(car.linear_velocity, to_ball)) / 2300.0)
        return out


class LoggedCombinedReward(RewardFunction[Any, GameState, float]):
    """Weighted sum of reward terms (same result as CombinedReward) that also remembers each
    weighted term from the last step in `last_terms`, so evaluation can report where reward comes from."""

    def __init__(self, *terms: Tuple[str, RewardFunction, float]):
        self.terms: Sequence[Tuple[str, RewardFunction, float]] = terms
        self.last_terms: Dict[str, Dict[Any, float]] = {}

    def reset(self, agents, initial_state, shared_info) -> None:
        for _, fn, _ in self.terms:
            fn.reset(agents, initial_state, shared_info)

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> Dict[Any, float]:
        total = {a: 0.0 for a in agents}
        self.last_terms = {}
        for name, fn, weight in self.terms:
            rewards = fn.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
            self.last_terms[name] = {a: float(weight * rewards[a]) for a in agents}
            for a in agents:
                total[a] += self.last_terms[name][a]
        return total


# ---------------------------------------------------------------- environment
class RocketLeagueEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, timeout_seconds: float = 20.0, no_touch_seconds: float = 8.0, opponent: str = "noop", start: str = "kickoff",
                 obs: str = "default"):
        super().__init__()
        if opponent not in OPPONENTS:
            raise ValueError(f"opponent must be one of {OPPONENTS}, got {opponent!r}")
        if start not in START_MODES:
            raise ValueError(f"start must be one of {START_MODES}, got {start!r}")
        if obs not in OBS_MODES:
            raise ValueError(f"obs must be one of {OBS_MODES}, got {obs!r}")
        self._opponent_mode = opponent
        self._timeout_seconds = timeout_seconds
        self._steps = 0

        self._lookup = LookupTableAction.make_lookup_table()
        self._noop_index = int(np.where((self._lookup == 0).all(axis=1))[0][0])
        # Ground-driving rows of the lookup table, keyed by (throttle, steer, boost, handbrake).
        # Columns are [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]; on the ground
        # the table sets yaw = steer and leaves pitch/roll/jump at 0.
        self._jump_in_place = int(np.where((self._lookup == [0, 0, 0, 0, 0, 1, 0, 0]).all(axis=1))[0][0])
        self._ground = {
            (int(r[0]), int(r[1]), int(r[6]), int(r[7])): i
            for i, r in enumerate(self._lookup)
            if r[2] == 0 and r[4] == 0 and r[5] == 0 and r[3] == r[1]
        }

        self._reward = LoggedCombinedReward(
            ("goal", GoalReward(), 10.0),
            ("touch", TouchReward(), 0.5),
            ("ball_to_goal_vel", BallToGoalVelocityReward(), 1.0),
            ("speed_to_ball", SpeedTowardBallReward(), 0.1),
        )
        self._rlgym = RLGym(
            state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), make_start_mutator(start)),
            obs_builder=CarFrameObs() if obs == "relative" else DefaultObs(zero_padding=None),
            action_parser=RepeatAction(LookupTableAction(), repeats=TICK_SKIP),
            reward_fn=self._reward,
            termination_cond=GoalCondition(),
            truncation_cond=AnyCondition(TimeoutCondition(timeout_seconds), NoTouchTimeoutCondition(no_touch_seconds)),
            transition_engine=RocketSimEngine(),
        )

        obs = self._rlgym.reset()
        self._agents: List[Any] = list(obs.keys())
        # The learning agent is the blue car, the other one is the opponent.
        self._me = next(a for a in self._agents if self._rlgym.state.cars[a].team_num == BLUE_TEAM)
        self._opp = next(a for a in self._agents if a != self._me)

        obs_dim = int(obs[self._me].shape[0])
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Discrete(len(self._lookup))  # 90

    def _chaser_action(self) -> int:
        """Scripted ball-chaser: full throttle, steer toward the ball, boost when well aligned and far.
        Ground-only (never jumps or flips), so it is a simple but real opponent that contests the ball."""
        car = self._rlgym.state.cars[self._opp]
        if not car.on_ground:
            # Upside down on its roof: jumping flips it back onto its wheels. (chaser_v1 just waited,
            # so after the first hard hit it was stuck for the rest of the episode.)
            if self._opponent_mode == "chaser" and car.physics.up[2] < 0.3:
                return self._jump_in_place
            return self._noop_index
        phys = car.physics
        to_ball = self._rlgym.state.ball.position - phys.position
        dist = float(np.linalg.norm(to_ball[:2])) + 1e-6
        # angle > 0 means the ball is to the car's left; steer +1 turns right, so flip the sign
        angle = float(np.arctan2(np.dot(to_ball, phys.left), np.dot(to_ball, phys.forward)))
        steer = 0 if abs(angle) < 0.12 else (-1 if angle > 0 else 1)
        boost = int(abs(angle) < 0.3 and dist > 1000 and car.boost_amount > 0)
        handbrake = int(abs(angle) > 1.8 and dist < 1500)  # tighten the turn when the ball is behind
        return self._ground[(1, steer, boost, handbrake)]

    def _opponent_action(self) -> int:
        if self._opponent_mode == "random":
            return int(self.np_random.integers(len(self._lookup)))
        if self._opponent_mode in ("chaser", "chaser_v1"):
            return self._chaser_action()
        return self._noop_index

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)  # KickoffMutator picks spawns with Python's global `random`
        obs = self._rlgym.reset()
        self._steps = 0
        return obs[self._me].astype(np.float32), {}

    def step(self, action):
        actions = {
            self._me: np.array([int(action)]),
            self._opp: np.array([self._opponent_action()]),
        }
        obs, rewards, terminated, truncated = self._rlgym.step(actions)
        state = self._rlgym.state
        self._steps += 1
        goal_for = bool(state.goal_scored and state.scoring_team == BLUE_TEAM)
        goal_against = bool(state.goal_scored and state.scoring_team != BLUE_TEAM)
        end_reason = None
        if terminated[self._me]:
            end_reason = "goal_for" if goal_for else ("goal_against" if goal_against else "terminated")
        elif truncated[self._me]:
            # The two truncation conditions are OR-ed, so infer which fired from elapsed game time.
            elapsed = self._steps * TICK_SKIP / 120.0
            end_reason = "timeout" if elapsed >= self._timeout_seconds - 1e-6 else "no_touch_timeout"
        info = {
            "touched": bool(state.cars[self._me].ball_touches > 0),
            "goal_for": goal_for,
            "goal_against": goal_against,
            "end_reason": end_reason,
            "reward_terms": {k: v[self._me] for k, v in self._reward.last_terms.items()},
        }
        return (
            obs[self._me].astype(np.float32),
            float(rewards[self._me]),
            bool(terminated[self._me]),
            bool(truncated[self._me]),
            info,
        )

    def close(self):
        self._rlgym.close()
