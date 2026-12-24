"""Main entry point for CartPole Q-learning laboratory work."""

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from PIL import Image

from src.config import (
    ROOT_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    ANIMATION_DIR,
    EXPERIMENTS,
    SEEDS,
    MAX_STEPS,
    TEST_EPISODES,
    TARGET_MEAN_REWARD,
)

from src.agent import QLearningAgent
from src.utils import load_json


def print_header():
    """Display laboratory work information."""

    print("=" * 70)
    print("LABORATORY WORK No. 6")
    print("CARTPOLE REINFORCEMENT LEARNING")
    print("=" * 70)
    print("Environment: CartPole-v1")
    print("Framework: Gymnasium")
    print("Algorithm: Tabular Q-learning")
    print("Exploration: Epsilon-greedy")
    print("Computing device: CPU")
    print("=" * 70)


def verify_files():
    """Verify saved project artifacts."""

    print()
    print("=" * 70)
    print("SAVED PROJECT RESULTS VERIFICATION")
    print("=" * 70)

    required_results = [
        "cartpole_environment.png",
        "experiment_runs.csv",
        "experiment_summary.csv",
        "selected_agent.json",
        "test_runs.csv",
        "test_episode_rewards.csv",
        "test_configuration_summary.csv",
        "test_comparison.csv",
        "test_summary.json",
        "demo_summary.json",
        "training_curves.png",
        "validation_curves.png",
        "epsilon_schedule.png",
        "test_comparison.png",
        "q_table_heatmap.png",
    ]

    paths = [
        RESULTS_DIR / filename
        for filename in required_results
    ]

    paths.extend([
        MODEL_DIR / "best_agent.npz",
        ANIMATION_DIR / "cartpole_random.gif",
        ANIMATION_DIR / "cartpole_trained.gif",
    ])

    for name in EXPERIMENTS:

        for seed in SEEDS:

            run_name = f"{name}_seed_{seed}"

            paths.extend([
                MODEL_DIR
                / "runs"
                / f"{run_name}.npz",

                RESULTS_DIR
                / "training"
                / f"{run_name}.csv",

                RESULTS_DIR
                / "training"
                / f"{run_name}_summary.json",
            ])

    for path in paths:

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty file: {path}"
            )

        if path.suffix.lower() in (
            ".png",
            ".gif",
        ):

            with Image.open(path) as image:
                image.verify()

        print(
            f"{path.relative_to(ROOT_DIR)}: OK"
        )

    print("-" * 70)
    print(f"Verified files: {len(paths)}")
    print("ALL REQUIRED FILES VERIFIED")

    return len(paths)


def verify_results():
    """Verify numerical consistency of saved results."""

    from src.experiments import (
        validate_experiment_results,
    )

    from src.evaluate import validate_test_results

    runs = pd.read_csv(
        RESULTS_DIR / "experiment_runs.csv"
    )

    configurations = pd.read_csv(
        RESULTS_DIR / "experiment_summary.csv"
    )

    test_runs = pd.read_csv(
        RESULTS_DIR / "test_runs.csv"
    )

    test_episodes = pd.read_csv(
        RESULTS_DIR / "test_episode_rewards.csv"
    )

    selection = load_json(
        RESULTS_DIR / "selected_agent.json"
    )

    test_summary = load_json(
        RESULTS_DIR / "test_summary.json"
    )

    demo = load_json(
        RESULTS_DIR / "demo_summary.json"
    )

    validate_experiment_results(
        runs,
        configurations,
    )

    validate_test_results(
        test_runs,
        test_episodes,
    )

    agent = QLearningAgent.load(
        MODEL_DIR / "best_agent.npz"
    )

    assert (
        agent.config.name
        == selection["experiment"]
    )

    assert (
        agent.seed
        == int(selection["seed"])
    )

    assert (
        agent.q_table.shape
        == agent.config.q_table_shape
    )

    assert np.isfinite(agent.q_table).all()

    source_agent = QLearningAgent.load(
        ROOT_DIR / selection["source_model"]
    )

    assert np.array_equal(
        agent.q_table,
        source_agent.q_table,
    )

    print("SELECTED MODEL WEIGHTS TEST: OK")

    for _, row in test_runs.iterrows():

        subset = test_episodes.loc[
            (
                test_episodes["experiment"]
                == row["experiment"]
            )
            & (
                test_episodes["seed"]
                == row["seed"]
            )
        ]

        rewards = subset["reward"].to_numpy(
            dtype=float
        )

        assert len(rewards) == TEST_EPISODES

        assert np.isclose(
            np.mean(rewards),
            row["mean_reward"],
        )

        assert np.isclose(
            np.std(rewards),
            row["std_reward"],
        )

        assert np.isclose(
            np.mean(rewards >= MAX_STEPS) * 100,
            row["full_episode_rate_percent"],
        )

    print("INDEPENDENT TEST METRICS TEST: OK")

    selected_test = test_runs.loc[
        test_runs["selected"] == True
    ].iloc[0]

    assert (
        selected_test["experiment"]
        == selection["experiment"]
    )

    assert (
        int(selected_test["seed"])
        == int(selection["seed"])
    )

    assert np.isclose(
        selected_test["mean_reward"],
        test_summary[
            "selected_agent"
        ]["mean_reward"],
    )

    print("TEST SUMMARY CONSISTENCY TEST: OK")

    for policy in ("random", "trained"):

        info = demo[policy]

        path = ROOT_DIR / info["file"]

        with Image.open(path) as image:

            assert image.format == "GIF"

            assert (
                image.n_frames
                == info["frames"]
            )

        assert 0 < info["steps"] <= MAX_STEPS

    print("ANIMATION CONSISTENCY TEST: OK")

    return (
        runs,
        configurations,
        selection,
        test_summary,
        demo,
    )


def show_summary():
    """Display and verify completed laboratory work."""

    verified_files = verify_files()

    (
        runs,
        configurations,
        selection,
        test_summary,
        demo,
    ) = verify_results()

    print()
    print("=" * 70)
    print("EXPERIMENT INFORMATION")
    print("=" * 70)

    print(
        f"Configurations: {len(EXPERIMENTS)}"
    )

    print(f"Random seeds: {SEEDS}")

    print(
        f"Completed training runs: {len(runs)}"
    )

    print(
        f"Total training episodes: "
        f"{int(runs['episodes'].sum()):,}"
    )

    print(
        f"Total training steps: "
        f"{int(runs['training_steps'].sum()):,}"
    )

    print()
    print("=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    columns = [
        "experiment",
        "states",
        "mean_validation_reward",
        "std_validation_reward",
    ]

    print(
        configurations[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print()
    print("=" * 70)
    print("SELECTED BEST AGENT")
    print("=" * 70)

    print(
        f"Configuration: "
        f"{selection['experiment']}"
    )

    print(f"Seed: {selection['seed']}")

    print(f"Bins: {selection['bins']}")

    print(
        f"Discrete states: {selection['states']}"
    )

    print(
        f"Q-values: {selection['q_values']}"
    )

    print(
        f"Best training episode: "
        f"{selection['best_episode']}"
    )

    print(
        f"Best validation reward: "
        f"{selection['best_validation_mean']:.2f}"
    )

    print()
    print("=" * 70)
    print("INDEPENDENT TEST RESULTS")
    print("=" * 70)

    baseline = test_summary["baseline"]
    trained = test_summary["selected_agent"]

    print(
        f"{'Metric':<30}"
        f"{'Random':>15}"
        f"{'Trained':>15}"
    )

    print("-" * 60)

    metrics = [
        ("Mean reward", "mean_reward"),
        ("Standard deviation", "std_reward"),
        (
            "Full episode rate (%)",
            "full_episode_rate_percent",
        ),
        (
            "Target episode rate (%)",
            "target_rate_percent",
        ),
    ]

    for label, key in metrics:

        print(
            f"{label:<30}"
            f"{baseline[key]:>15.2f}"
            f"{trained[key]:>15.2f}"
        )

    print("-" * 60)

    print(
        f"Reward gain: "
        f"{test_summary['reward_gain']:+.2f}"
    )

    print(
        f"Relative improvement: "
        f"{test_summary['relative_improvement_percent']:+.2f}%"
    )

    print(
        f"Reward ratio: "
        f"{test_summary['reward_ratio']:.2f}x"
    )

    print(
        f"Target mean reward: "
        f"{TARGET_MEAN_REWARD:.2f}"
    )

    print(
        f"Target reached: "
        f"{trained['target_reached']}"
    )

    print()
    print("=" * 70)
    print("DEMONSTRATION RESULTS")
    print("=" * 70)

    print(
        f"Random agent reward: "
        f"{demo['random']['reward']:.0f}"
    )

    print(
        f"Trained agent reward: "
        f"{demo['trained']['reward']:.0f}"
    )

    print(f"Verified result files: {verified_files}")

    print("=" * 70)
    print("PROJECT VERIFICATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


def render_agent(random_policy=False, seed=300000):
    """Demonstrate the agent in a real-time simulation."""

    from src.environment import create_environment

    agent = None

    if not random_policy:

        agent = QLearningAgent.load(
            MODEL_DIR / "best_agent.npz"
        )

    env = create_environment(
        render_mode="human",
        max_steps=MAX_STEPS,
    )

    rng = np.random.default_rng(
        seed + 1000000
    )

    title = (
        "Random policy"
        if random_policy
        else "Trained Q-learning"
    )

    print("=" * 70)
    print("CARTPOLE LIVE DEMONSTRATION")
    print("=" * 70)
    print(f"Agent: {title}")
    print(f"Environment seed: {seed}")
    print("Press Ctrl+C in the terminal to stop.")

    total_reward = 0.0
    steps = 0
    interrupted = False

    try:

        observation, _ = env.reset(seed=seed)

        for step in range(1, MAX_STEPS + 1):

            if agent is None:

                action = int(
                    rng.integers(0, 2)
                )

            else:

                state = agent.discretize(
                    observation
                )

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

            steps = step

            if (
                step % 100 == 0
                or terminated
                or truncated
            ):

                print(
                    f"Step: {step:3d} | "
                    f"Reward: {total_reward:.0f}"
                )

            if terminated or truncated:
                break

    except KeyboardInterrupt:

        interrupted = True

        print("Demonstration interrupted.")

    finally:
        env.close()

    print("=" * 70)
    print(f"Episode steps: {steps}")
    print(f"Episode reward: {total_reward:.0f}")

    print(
        f"Maximum episode completed: "
        f"{steps == MAX_STEPS}"
    )

    if not interrupted:
        print("DEMONSTRATION COMPLETED")

    print("=" * 70)


def main():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "CartPole reinforcement learning "
            "with tabular Q-learning"
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--train",
        action="store_true",
        help="Run all comparative training experiments",
    )

    group.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short training smoke test",
    )

    group.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate all trained agents",
    )

    group.add_argument(
        "--visualize",
        action="store_true",
        help="Generate figures and GIF animations",
    )

    group.add_argument(
        "--render",
        action="store_true",
        help="Launch the live CartPole demonstration",
    )

    group.add_argument(
        "--test",
        action="store_true",
        help="Run automated tests",
    )

    parser.add_argument(
        "--random",
        action="store_true",
        help="Use a random agent in demonstration mode",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=300000,
        help="Environment seed for demonstration",
    )

    args = parser.parse_args()

    if args.random and not args.render:

        parser.error(
            "--random requires --render"
        )

    print_header()

    if args.train:

        from src.experiments import run_experiments

        run_experiments()

    elif args.smoke:

        from src.train import run_smoke_test

        run_smoke_test()

    elif args.evaluate:

        from src.evaluate import run_evaluation

        run_evaluation()

    elif args.visualize:

        from src.visualization import run_visualization

        run_visualization()

    elif args.render:

        render_agent(
            random_policy=args.random,
            seed=args.seed,
        )

    elif args.test:

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-v",
            ],
            cwd=ROOT_DIR,
        )

        return result.returncode

    else:

        show_summary()

    return 0


if __name__ == "__main__":
    sys.exit(main())