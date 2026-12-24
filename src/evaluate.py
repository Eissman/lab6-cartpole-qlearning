"""Independent evaluation of trained CartPole agents."""

import time

import numpy as np
import pandas as pd

from src.config import (
    EXPERIMENTS,
    SEEDS,
    MODEL_DIR,
    RESULTS_DIR,
    MAX_STEPS,
    TEST_EPISODES,
    TEST_SEED_START,
    TARGET_MEAN_REWARD,
)

from src.agent import QLearningAgent
from src.environment import create_environment
from src.utils import (
    load_json,
    save_json,
    calculate_reward_statistics,
)


def evaluate_policy(agent=None):
    """Evaluate a greedy agent or a random policy."""

    env = create_environment(max_steps=MAX_STEPS)

    rewards = []
    start = time.perf_counter()

    if agent is not None:
        original_q_table = agent.q_table.copy()
        original_visits = agent.visit_counts.copy()
        original_epsilon = agent.epsilon
        original_updates = agent.update_count

    try:
        for episode in range(TEST_EPISODES):

            seed = TEST_SEED_START + episode

            observation, _ = env.reset(seed=seed)

            rng = np.random.default_rng(seed + 1000000)

            total_reward = 0.0

            for _ in range(MAX_STEPS):

                if agent is None:
                    action = int(rng.integers(0, 2))

                else:
                    state = agent.discretize(observation)

                    action = agent.select_action(
                        state,
                        explore=False,
                    )

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    _,
                ) = env.step(action)

                total_reward += float(reward)

                if terminated or truncated:
                    break

            rewards.append(total_reward)

    finally:
        env.close()

    elapsed = time.perf_counter() - start

    if agent is not None:

        assert np.array_equal(
            original_q_table,
            agent.q_table,
        ), "Q-table changed during evaluation."

        assert np.array_equal(
            original_visits,
            agent.visit_counts,
        ), "Visit counts changed during evaluation."

        assert original_epsilon == agent.epsilon

        assert original_updates == agent.update_count

    assert len(rewards) == TEST_EPISODES

    assert all(
        0 <= reward <= MAX_STEPS
        for reward in rewards
    )

    return rewards, elapsed


def make_result(
    experiment,
    seed,
    rewards,
    elapsed,
    selected=False,
):
    """Build an evaluation summary."""

    statistics = calculate_reward_statistics(
        rewards,
        max_steps=MAX_STEPS,
        target_reward=TARGET_MEAN_REWARD,
    )

    return {
        "experiment": experiment,
        "seed": seed,
        "selected": selected,
        **statistics,
        "evaluation_seconds": elapsed,
        "target_reached": (
            statistics["mean_reward"]
            >= TARGET_MEAN_REWARD
        ),
    }


def print_result(result):
    """Display evaluation metrics."""

    print("-" * 70)
    print(f"Experiment: {result['experiment']}")
    print(f"Seed: {result['seed']}")
    print(f"Episodes: {result['episodes']}")

    print(
        f"Mean reward: "
        f"{result['mean_reward']:.2f}"
    )

    print(
        f"Standard deviation: "
        f"{result['std_reward']:.2f}"
    )

    print(
        f"Median reward: "
        f"{result['median_reward']:.2f}"
    )

    print(
        f"Minimum reward: "
        f"{result['min_reward']:.2f}"
    )

    print(
        f"Maximum reward: "
        f"{result['max_reward']:.2f}"
    )

    print(
        f"Full episodes: "
        f"{result['full_episode_rate_percent']:.2f}%"
    )

    print(
        f"Episodes with reward >= {TARGET_MEAN_REWARD}: "
        f"{result['target_rate_percent']:.2f}%"
    )

    print(
        f"Evaluation time: "
        f"{result['evaluation_seconds']:.2f}s"
    )

    print(
        f"Target reached: "
        f"{result['target_reached']}"
    )

    print("EVALUATION TEST: OK")


def append_episode_records(
    records,
    experiment,
    seed,
    rewards,
    selected=False,
):
    """Save individual episode rewards."""

    for index, reward in enumerate(rewards):

        records.append({
            "experiment": experiment,
            "seed": seed,
            "selected": selected,
            "episode": index + 1,
            "environment_seed": (
                TEST_SEED_START + index
            ),
            "reward": reward,
            "full_episode": reward >= MAX_STEPS,
        })


def summarize_configurations(runs):
    """Aggregate independent test results across seeds."""

    records = []

    for name in EXPERIMENTS:

        group = runs.loc[
            runs["experiment"] == name
        ]

        rewards = group[
            "mean_reward"
        ].to_numpy(dtype=float)

        records.append({
            "experiment": name,
            "runs": len(group),
            "mean_test_reward": float(
                np.mean(rewards)
            ),
            "std_test_reward": float(
                np.std(rewards)
            ),
            "min_run_mean": float(
                np.min(rewards)
            ),
            "max_run_mean": float(
                np.max(rewards)
            ),
            "mean_full_episode_rate": float(
                group[
                    "full_episode_rate_percent"
                ].mean()
            ),
            "successful_runs": int(
                group["target_reached"].sum()
            ),
        })

    return pd.DataFrame(records)


def validate_test_results(runs, episodes):
    """Verify paired and complete test results."""

    expected_policies = (
        len(EXPERIMENTS) * len(SEEDS) + 1
    )

    assert len(runs) == expected_policies

    assert len(episodes) == (
        expected_policies * TEST_EPISODES
    )

    expected_seeds = set(
        range(
            TEST_SEED_START,
            TEST_SEED_START + TEST_EPISODES,
        )
    )

    for _, group in episodes.groupby(
        ["experiment", "seed"]
    ):

        assert len(group) == TEST_EPISODES

        assert set(
            group["environment_seed"]
        ) == expected_seeds

        assert group["episode"].is_unique

        assert group["reward"].between(
            0, MAX_STEPS
        ).all()

    assert int(runs["selected"].sum()) == 1

    print("TEST EPISODE COUNT TEST: OK")
    print("PAIRED ENVIRONMENT SEEDS TEST: OK")
    print("REWARD RANGE TEST: OK")
    print("SELECTED AGENT TEST: OK")


def run_evaluation():
    """Evaluate all saved policies."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection = load_json(
        RESULTS_DIR / "selected_agent.json"
    )

    selected_experiment = selection["experiment"]
    selected_seed = int(selection["seed"])

    print("=" * 70)
    print("CARTPOLE INDEPENDENT TEST EVALUATION")
    print("=" * 70)
    print(f"Test episodes per policy: {TEST_EPISODES}")
    print(f"Maximum episode steps: {MAX_STEPS}")

    print(
        f"Test seeds: {TEST_SEED_START} - "
        f"{TEST_SEED_START + TEST_EPISODES - 1}"
    )

    print(
        f"Selected experiment: "
        f"{selected_experiment}"
    )

    print(f"Selected seed: {selected_seed}")
    print("Exploration during trained agent evaluation: False")
    print("=" * 70)

    results = []
    episode_records = []

    print()
    print("=" * 70)
    print("RANDOM POLICY BASELINE")
    print("=" * 70)

    rewards, elapsed = evaluate_policy()

    baseline = make_result(
        experiment="random",
        seed=-1,
        rewards=rewards,
        elapsed=elapsed,
    )

    results.append(baseline)

    append_episode_records(
        episode_records,
        "random",
        -1,
        rewards,
    )

    print_result(baseline)

    selected_result = None

    for name, config in EXPERIMENTS.items():

        for seed in SEEDS:

            print()
            print("=" * 70)
            print(
                f"TESTING: {name.upper()}, "
                f"SEED {seed}"
            )
            print("=" * 70)

            is_selected = (
                name == selected_experiment
                and seed == selected_seed
            )

            source_path = (
                MODEL_DIR
                / "runs"
                / f"{name}_seed_{seed}.npz"
            )

            model_path = source_path

            if is_selected:

                model_path = (
                    MODEL_DIR / "best_agent.npz"
                )

            agent = QLearningAgent.load(model_path)

            assert agent.config.name == name
            assert agent.seed == seed

            assert (
                agent.q_table.shape
                == config.q_table_shape
            )

            if is_selected:

                source_agent = QLearningAgent.load(
                    source_path
                )

                assert np.array_equal(
                    agent.q_table,
                    source_agent.q_table,
                )

            rewards, elapsed = evaluate_policy(agent)

            result = make_result(
                experiment=name,
                seed=seed,
                rewards=rewards,
                elapsed=elapsed,
                selected=is_selected,
            )

            results.append(result)

            append_episode_records(
                episode_records,
                name,
                seed,
                rewards,
                selected=is_selected,
            )

            print_result(result)

            if is_selected:
                selected_result = result

    if selected_result is None:
        raise RuntimeError("Selected agent was not evaluated.")

    runs = pd.DataFrame(results)
    episodes = pd.DataFrame(episode_records)

    validate_test_results(runs, episodes)

    configuration_summary = (
        summarize_configurations(runs)
    )

    comparison = pd.DataFrame([
        {
            **baseline,
            "policy": "Random policy",
        },
        {
            **selected_result,
            "policy": "Trained Q-learning",
        },
    ])

    runs.to_csv(
        RESULTS_DIR / "test_runs.csv",
        index=False,
    )

    episodes.to_csv(
        RESULTS_DIR / "test_episode_rewards.csv",
        index=False,
    )

    configuration_summary.to_csv(
        RESULTS_DIR / "test_configuration_summary.csv",
        index=False,
    )

    comparison.to_csv(
        RESULTS_DIR / "test_comparison.csv",
        index=False,
    )

    reward_gain = (
        selected_result["mean_reward"]
        - baseline["mean_reward"]
    )

    improvement = (
        reward_gain
        / baseline["mean_reward"]
        * 100
    )

    reward_ratio = (
        selected_result["mean_reward"]
        / baseline["mean_reward"]
    )

    summary = {
        "test_episodes": TEST_EPISODES,
        "test_seed_start": TEST_SEED_START,
        "baseline": baseline,
        "selected_agent": selected_result,
        "reward_gain": reward_gain,
        "relative_improvement_percent": improvement,
        "reward_ratio": reward_ratio,
    }

    save_json(
        summary,
        RESULTS_DIR / "test_summary.json",
    )

    print()
    print("=" * 70)
    print("FINAL CONFIGURATION COMPARISON")
    print("=" * 70)

    print(
        configuration_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print()
    print("=" * 70)
    print("RANDOM POLICY VS TRAINED Q-LEARNING")
    print("=" * 70)

    columns = [
        "policy",
        "mean_reward",
        "std_reward",
        "full_episode_rate_percent",
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print("-" * 70)
    print(f"Absolute reward gain: {reward_gain:+.2f}")
    print(f"Relative improvement: {improvement:+.2f}%")
    print(f"Reward ratio: {reward_ratio:.2f}x")
    print()

    print("SAVED EVALUATION FILES:")

    for filename in (
        "test_runs.csv",
        "test_episode_rewards.csv",
        "test_configuration_summary.csv",
        "test_comparison.csv",
        "test_summary.json",
    ):

        path = RESULTS_DIR / filename

        assert path.is_file()
        assert path.stat().st_size > 0

        print(f"{filename}: OK")

    print("=" * 70)
    print("ALL EVALUATION TESTS PASSED")
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()