"""Utility functions for reinforcement learning experiments."""

import json
import random

from pathlib import Path

import numpy as np

from src.config import (
    SEED,
    MAX_STEPS,
    TARGET_MEAN_REWARD,
    ROLLING_WINDOW,
)


def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as file:

        json.dump(

            data,

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False
        )


def load_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def format_duration(seconds):

    hours, remainder = divmod(int(seconds), 3600)

    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def calculate_reward_statistics(

    rewards,

    max_steps=MAX_STEPS,

    target_reward=TARGET_MEAN_REWARD
):

    rewards = np.asarray(
        rewards,
        dtype=np.float64
    )

    if rewards.ndim != 1 or len(rewards) == 0:

        raise ValueError("Invalid reward sequence.")

    if not np.isfinite(rewards).all():

        raise ValueError("Non-finite rewards.")

    return {

        "episodes": len(rewards),

        "mean_reward": float(rewards.mean()),

        "std_reward": float(rewards.std()),

        "median_reward": float(np.median(rewards)),

        "min_reward": float(rewards.min()),

        "max_reward": float(rewards.max()),

        "full_episode_rate_percent": float(

            np.mean(rewards >= max_steps) * 100
        ),

        "target_rate_percent": float(

            np.mean(rewards >= target_reward) * 100
        ),
    }


def moving_average(values, window=ROLLING_WINDOW):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if window < 1:

        raise ValueError("Window must be positive.")

    if values.ndim != 1:

        raise ValueError("Expected one-dimensional values.")

    if len(values) == 0:

        return values.copy()

    cumulative = np.concatenate((

        [0.0],

        np.cumsum(values)
    ))

    endpoints = np.arange(
        1,
        len(values) + 1
    )

    starts = np.maximum(
        endpoints - window,
        0
    )

    return (

        cumulative[endpoints]

        - cumulative[starts]

    ) / (endpoints - starts)


def run_tests():

    print("=" * 65)

    print("UTILITY MODULE TESTS")

    print("=" * 65)

    statistics = calculate_reward_statistics(

        [100, 200, 300, 400, 500]
    )

    assert statistics["mean_reward"] == 300

    assert statistics["min_reward"] == 100

    assert statistics["max_reward"] == 500

    assert statistics["full_episode_rate_percent"] == 20

    print("REWARD STATISTICS TEST: OK")

    assert np.allclose(

        moving_average([1, 2, 3, 4], window=2),

        [1.0, 1.5, 2.5, 3.5]
    )

    print("MOVING AVERAGE TEST: OK")

    assert format_duration(3661) == "01:01:01"

    print("TIME FORMATTING TEST: OK")

    set_seed(SEED)

    first = np.random.rand(5)

    set_seed(SEED)

    assert np.array_equal(

        first,

        np.random.rand(5)
    )

    print("SEED REPRODUCIBILITY TEST: OK")

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:

        path = Path(directory) / "test.json"

        save_json(statistics, path)

        assert load_json(path) == statistics

    print("JSON OPERATIONS TEST: OK")

    print("=" * 65)

    print("ALL UTILITY TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    run_tests()