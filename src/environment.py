"""CartPole environment initialization and validation."""

import gymnasium as gym
import numpy as np

from PIL import Image

from src.config import (
    ENV_NAME,
    MAX_STEPS,
    NUM_OBSERVATIONS,
    NUM_ACTIONS,
    SEED,
    RESULTS_DIR,
    STATE_NAMES,
    ACTION_NAMES,
)


# ============================================================
# ENVIRONMENT CREATION
# ============================================================

def create_environment(

    render_mode=None,

    max_steps=MAX_STEPS
):
    """Create the CartPole-v1 environment."""

    return gym.make(

        ENV_NAME,

        render_mode=render_mode,

        max_episode_steps=max_steps
    )


# ============================================================
# ENVIRONMENT INFORMATION
# ============================================================

def print_environment_info(env):

    print("=" * 65)

    print("CARTPOLE ENVIRONMENT INFORMATION")

    print("=" * 65)

    print(f"Gymnasium version: {gym.__version__}")

    print(f"Environment: {ENV_NAME}")

    print(f"Observation space: {env.observation_space}")

    print(f"Action space: {env.action_space}")

    print(f"Observation dimensions: {NUM_OBSERVATIONS}")

    print(f"Available actions: {NUM_ACTIONS}")

    print(f"Episode limit: {env.spec.max_episode_steps}")

    print("-" * 65)

    print("STATE VARIABLES")

    for index, name in enumerate(STATE_NAMES):

        low = env.observation_space.low[index]

        high = env.observation_space.high[index]

        print(

            f"{index}: {name:<24} [{low}, {high}]"
        )

    print("-" * 65)

    print("ACTIONS")

    for index, name in enumerate(ACTION_NAMES):

        print(f"{index}: {name}")

    print("=" * 65)


# ============================================================
# ENVIRONMENT PREVIEW
# ============================================================

def save_environment_preview():

    env = create_environment(

        render_mode="rgb_array"
    )

    try:

        env.reset(seed=SEED)

        frame = env.render()

        assert frame is not None

        assert frame.ndim == 3

        assert frame.shape[2] == 3

        assert frame.dtype == np.uint8

        RESULTS_DIR.mkdir(

            parents=True,

            exist_ok=True
        )

        path = (

            RESULTS_DIR / "cartpole_environment.png"
        )

        Image.fromarray(frame).save(path)

        print(f"Frame shape: {frame.shape}")

        print(f"Saved: {path}")

        print("ENVIRONMENT RENDER TEST: OK")

        return path

    finally:

        env.close()


# ============================================================
# REPRODUCIBILITY TEST
# ============================================================

def test_environment_reproducibility():

    env_1 = create_environment()

    env_2 = create_environment()

    try:

        state_1, _ = env_1.reset(seed=SEED)

        state_2, _ = env_2.reset(seed=SEED)

        assert np.array_equal(

            state_1,

            state_2
        )

        actions = [0, 1, 1, 0, 1, 0, 0, 1]

        for action in actions:

            output_1 = env_1.step(action)

            output_2 = env_2.step(action)

            assert np.array_equal(

                output_1[0],

                output_2[0]
            )

            assert output_1[1:4] == output_2[1:4]

            if output_1[2] or output_1[3]:

                break

        print("ENVIRONMENT REPRODUCIBILITY TEST: OK")

    finally:

        env_1.close()

        env_2.close()


# ============================================================
# ENVIRONMENT TESTS
# ============================================================

def run_environment_tests():

    env = create_environment()

    try:

        state, info = env.reset(seed=SEED)

        print("\nInitial state:")

        print(state)

        assert state.shape == (NUM_OBSERVATIONS,)

        assert np.isfinite(state).all()

        assert env.observation_space.contains(state)

        print("OBSERVATION SPACE TEST: OK")

        assert env.action_space.n == NUM_ACTIONS

        assert env.action_space.contains(0)

        assert env.action_space.contains(1)

        print("ACTION SPACE TEST: OK")

        next_state, reward, terminated, truncated, info = (

            env.step(1)
        )

        assert next_state.shape == (NUM_OBSERVATIONS,)

        assert np.isfinite(next_state).all()

        assert reward == 1.0

        print(f"Next state: {next_state}")

        print(f"Reward: {reward}")

        print(f"Terminated: {terminated}")

        print(f"Truncated: {truncated}")

        print("ENVIRONMENT STEP TEST: OK")

        print("REWARD TEST: OK")

    finally:

        env.close()

    # Time limit verification

    short_env = create_environment(max_steps=1)

    try:

        short_env.reset(seed=SEED)

        _, _, terminated, truncated, _ = (

            short_env.step(0)
        )

        assert truncated

        assert not terminated

        print("TIME LIMIT TRUNCATION TEST: OK")

    finally:

        short_env.close()

    test_environment_reproducibility()

    save_environment_preview()

    print("=" * 65)

    print("ALL ENVIRONMENT TESTS PASSED")

    print("ENVIRONMENT MODULE COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    environment = create_environment()

    try:

        print_environment_info(environment)

    finally:

        environment.close()

    run_environment_tests()