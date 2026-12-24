"""Automated tests for the CartPole Q-learning project."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import (
    EXPERIMENTS,
    SEEDS,
    MAX_STEPS,
    TARGET_MEAN_REWARD,
    RESULTS_DIR,
    MODEL_DIR,
)

from src.environment import create_environment
from src.discretization import StateDiscretizer
from src.agent import QLearningAgent
from src.train import train_agent, evaluate_greedy

from src.utils import (
    set_seed,
    save_json,
    load_json,
    moving_average,
    calculate_reward_statistics,
)


@pytest.fixture
def config():
    """Default experiment configuration."""

    return EXPERIMENTS["original"]


@pytest.fixture
def agent(config):
    """Create a fresh Q-learning agent."""

    return QLearningAgent(
        config,
        seed=42,
    )


def test_configuration():

    assert MAX_STEPS == 500
    assert TARGET_MEAN_REWARD == 475.0

    assert len(EXPERIMENTS) == 3
    assert len(SEEDS) == 3
    assert len(set(SEEDS)) == len(SEEDS)

    assert sum(
        item.episodes * len(SEEDS)
        for item in EXPERIMENTS.values()
    ) == 45000


@pytest.mark.parametrize(
    "name,expected_states",
    [
        ("original", 5184),
        ("balanced", 1296),
        ("angle_focus", 144),
    ],
)
def test_state_count(name, expected_states):

    config = EXPERIMENTS[name]

    assert config.state_count == expected_states

    assert config.q_values_count == (
        expected_states * 2
    )


def test_seed_reproducibility():

    set_seed(42)
    first = np.random.random(10)

    set_seed(42)
    second = np.random.random(10)

    np.testing.assert_array_equal(
        first,
        second,
    )


def test_environment_reset():

    env = create_environment()

    try:

        observation, _ = env.reset(seed=42)

        assert observation.shape == (4,)

        assert env.observation_space.contains(
            observation
        )

        assert env.action_space.n == 2

    finally:
        env.close()


def test_environment_step():

    env = create_environment()

    try:

        env.reset(seed=42)

        (
            observation,
            reward,
            terminated,
            truncated,
            _,
        ) = env.step(1)

        assert observation.shape == (4,)
        assert reward == 1.0

        assert not terminated
        assert not truncated

    finally:
        env.close()


def test_environment_reproducibility():

    env1 = create_environment()
    env2 = create_environment()

    try:

        first, _ = env1.reset(seed=42)
        second, _ = env2.reset(seed=42)

        np.testing.assert_array_equal(
            first,
            second,
        )

        actions = [0, 1, 0, 1, 1]

        for action in actions:

            result1 = env1.step(action)
            result2 = env2.step(action)

            np.testing.assert_array_equal(
                result1[0],
                result2[0],
            )

            assert result1[1:4] == result2[1:4]

            if result1[2] or result1[3]:
                break

    finally:

        env1.close()
        env2.close()


def test_time_limit_truncation():

    env = create_environment(
        max_steps=1
    )

    try:

        env.reset(seed=42)

        _, _, terminated, truncated, _ = (
            env.step(0)
        )

        assert not terminated
        assert truncated

    finally:
        env.close()


@pytest.mark.parametrize(
    "name",
    list(EXPERIMENTS),
)
def test_discretization_boundaries(name):

    config = EXPERIMENTS[name]

    discretizer = StateDiscretizer(config)

    lower = np.array([
        bound[0]
        for bound in config.bounds
    ])

    upper = np.array([
        bound[1]
        for bound in config.bounds
    ])

    assert discretizer.discretize(lower) == (
        0, 0, 0, 0
    )

    expected_upper = tuple(
        count - 1
        for count in config.bins
    )

    assert (
        discretizer.discretize(upper)
        == expected_upper
    )


def test_discretization_clipping(config):

    discretizer = StateDiscretizer(config)

    lower = np.full(
        4, -100000.0
    )

    upper = np.full(
        4, 100000.0
    )

    assert discretizer.discretize(lower) == (
        0, 0, 0, 0
    )

    assert discretizer.discretize(upper) == tuple(
        count - 1
        for count in config.bins
    )


def test_discretization_random_states(config):

    discretizer = StateDiscretizer(config)

    rng = np.random.default_rng(42)

    for _ in range(100):

        observation = rng.normal(
            size=4
        )

        state = discretizer.discretize(
            observation
        )

        assert discretizer.is_valid_state(
            state
        )


def test_angle_focus_discretization():

    discretizer = StateDiscretizer(
        EXPERIMENTS["angle_focus"]
    )

    observation1 = [
        -2.0, -1.0, 0.05, 0.1
    ]

    observation2 = [
        2.0, 1.0, 0.05, 0.1
    ]

    state1 = discretizer.discretize(
        observation1
    )

    state2 = discretizer.discretize(
        observation2
    )

    assert state1 == state2
    assert state1[:2] == (0, 0)


def test_invalid_observation(config):

    discretizer = StateDiscretizer(config)

    with pytest.raises(ValueError):

        discretizer.discretize(
            [0.0, np.nan, 0.0, 0.0]
        )


@pytest.mark.parametrize(
    "name",
    list(EXPERIMENTS),
)
def test_q_table_initialization(name):

    config = EXPERIMENTS[name]

    agent = QLearningAgent(
        config,
        seed=42,
    )

    assert (
        agent.q_table.shape
        == config.q_table_shape
    )

    assert np.all(agent.q_table == 0)

    assert np.all(agent.visit_counts == 0)

    assert agent.update_count == 0


def test_greedy_actions(agent):

    state = (
        0, 0, 0, 0
    )

    agent.q_table[state] = [
        1.0, 5.0
    ]

    for _ in range(20):

        assert agent.select_action(
            state,
            explore=False,
        ) == 1


def test_epsilon_greedy_exploration(agent):

    state = (
        0, 0, 0, 0
    )

    agent.epsilon = 1.0

    actions = {
        agent.select_action(
            state,
            explore=True,
        )
        for _ in range(200)
    }

    assert actions == {0, 1}


def test_q_learning_update(agent):

    state = (
        0, 0, 0, 0
    )

    next_state = (
        1, 1, 1, 1
    )

    agent.q_table[state + (0,)] = 0.5

    agent.q_table[next_state] = [
        0.8, 1.0
    ]

    expected = 0.5 + agent.alpha * (
        1.0
        + agent.gamma * 1.0
        - 0.5
    )

    agent.update(
        state,
        0,
        1.0,
        next_state,
        terminated=False,
        truncated=False,
    )

    assert np.isclose(
        agent.q_table[state + (0,)],
        expected,
    )

    assert agent.update_count == 1

    assert agent.visit_counts.sum() == 1


def test_terminal_update(agent):

    state = (
        0, 0, 0, 0
    )

    next_state = (
        1, 1, 1, 1
    )

    agent.q_table[next_state] = [
        100.0, 100.0
    ]

    agent.update(
        state,
        0,
        1.0,
        next_state,
        terminated=True,
        truncated=False,
    )

    assert np.isclose(
        agent.q_table[state + (0,)],
        agent.alpha,
    )


def test_truncated_update(agent):

    state = (
        0, 0, 0, 0
    )

    next_state = (
        1, 1, 1, 1
    )

    agent.q_table[next_state] = [
        1.0, 2.0
    ]

    expected = agent.alpha * (
        1.0 + agent.gamma * 2.0
    )

    agent.update(
        state,
        0,
        1.0,
        next_state,
        terminated=False,
        truncated=True,
    )

    assert np.isclose(
        agent.q_table[state + (0,)],
        expected,
    )


def test_epsilon_decay(agent):

    initial = agent.epsilon

    agent.decay_epsilon()

    assert agent.epsilon < initial

    for _ in range(10000):

        agent.decay_epsilon()

    assert np.isclose(
        agent.epsilon,
        agent.epsilon_min,
    )


def test_agent_statistics(agent):

    state = (
        0, 0, 0, 0
    )

    agent.update(
        state,
        0,
        1.0,
        state,
        terminated=False,
        truncated=False,
    )

    statistics = agent.get_statistics()

    assert statistics["visited_states"] == 1

    assert (
        statistics["visited_state_action_pairs"]
        == 1
    )

    assert statistics["update_count"] == 1

    assert statistics["state_coverage_percent"] > 0


def test_model_save_load(agent, tmp_path):

    state = (
        0, 0, 0, 0
    )

    agent.update(
        state,
        1,
        1.0,
        state,
    )

    agent.decay_epsilon()

    path = tmp_path / "test_agent.npz"

    agent.save(path)

    loaded = QLearningAgent.load(path)

    np.testing.assert_array_equal(
        loaded.q_table,
        agent.q_table,
    )

    np.testing.assert_array_equal(
        loaded.visit_counts,
        agent.visit_counts,
    )

    assert loaded.seed == agent.seed

    assert (
        loaded.update_count
        == agent.update_count
    )

    assert loaded.epsilon == agent.epsilon


def test_json_roundtrip(tmp_path):

    path = tmp_path / "test.json"

    data = {
        "experiment": "angle_focus",
        "reward": 500.0,
    }

    save_json(data, path)

    assert load_json(path) == data


def test_moving_average():

    result = moving_average(
        [1, 2, 3, 4],
        window=2,
    )

    np.testing.assert_allclose(
        result,
        [1.0, 1.5, 2.5, 3.5],
    )


def test_reward_statistics():

    statistics = calculate_reward_statistics(
        [100, 200, 300, 400, 500]
    )

    assert statistics["episodes"] == 5

    assert statistics["mean_reward"] == 300

    assert statistics["min_reward"] == 100

    assert statistics["max_reward"] == 500

    assert (
        statistics["full_episode_rate_percent"]
        == 20.0
    )


def test_greedy_evaluation_immutability(agent):

    original_table = agent.q_table.copy()

    original_visits = agent.visit_counts.copy()

    original_epsilon = agent.epsilon

    rewards = evaluate_greedy(
        agent,
        episodes=3,
        seed_start=400000,
    )

    assert len(rewards) == 3

    assert all(
        0 < reward <= MAX_STEPS
        for reward in rewards
    )

    np.testing.assert_array_equal(
        original_table,
        agent.q_table,
    )

    np.testing.assert_array_equal(
        original_visits,
        agent.visit_counts,
    )

    assert agent.epsilon == original_epsilon


def test_short_training_run(config, tmp_path):

    short_config = replace(
        config,
        episodes=12,
        max_steps=40,
    )

    model_dir = tmp_path / "models"

    results_dir = tmp_path / "results"

    train_agent(
        config=short_config,
        seed=42,
        model_dir=model_dir,
        results_dir=results_dir,
        validation_interval=6,
        validation_episodes=3,
        log_interval=6,
    )

    history = pd.read_csv(
        results_dir / "original_seed_42.csv"
    )

    summary = load_json(
        results_dir
        / "original_seed_42_summary.json"
    )

    trained = QLearningAgent.load(
        model_dir / "original_seed_42.npz"
    )

    assert len(history) == 12

    assert (
        history["validation_mean"]
        .notna()
        .sum()
        == 2
    )

    assert summary["episodes"] == 12

    assert trained.update_count > 0

    assert np.any(trained.q_table != 0)

    assert history["reward"].between(
        0, 40
    ).all()


def test_saved_experiment_results():

    runs = pd.read_csv(
        RESULTS_DIR / "experiment_runs.csv"
    )

    assert len(runs) == 9

    assert not runs.duplicated(
        subset=["experiment", "seed"]
    ).any()

    assert runs["episodes"].sum() == 45000


def test_saved_best_agent():

    selection = load_json(
        RESULTS_DIR / "selected_agent.json"
    )

    agent = QLearningAgent.load(
        MODEL_DIR / "best_agent.npz"
    )

    assert (
        agent.config.name
        == selection["experiment"]
    )

    assert agent.seed == selection["seed"]

    assert np.isfinite(agent.q_table).all()


def test_saved_independent_evaluation():

    summary = load_json(
        RESULTS_DIR / "test_summary.json"
    )

    baseline = summary["baseline"]

    trained = summary["selected_agent"]

    assert (
        trained["episodes"]
        == baseline["episodes"]
    )

    assert np.isclose(
        summary["reward_gain"],
        trained["mean_reward"]
        - baseline["mean_reward"],
    )


def test_saved_project_results():

    from main import verify_results

    runs, configurations, selection, summary, demo = (
        verify_results()
    )

    assert len(runs) == 9

    assert len(configurations) == 3

    assert selection["experiment"] in EXPERIMENTS

    assert "selected_agent" in summary

    assert "trained" in demo