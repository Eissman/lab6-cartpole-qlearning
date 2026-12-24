"""Training pipeline for the CartPole Q-learning agent."""

import argparse
import csv
import time

from collections import deque
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.config import (
    EXPERIMENTS,
    SEED,
    MODEL_DIR,
    RESULTS_DIR,
    ROLLING_WINDOW,
    LOG_INTERVAL,
    VALIDATION_INTERVAL,
    VALIDATION_EPISODES,
    VALIDATION_SEED_START,
)

from src.agent import QLearningAgent

from src.environment import create_environment

from src.utils import (
    save_json,
    calculate_reward_statistics,
    format_duration,
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

RUNS_MODEL_DIR = MODEL_DIR / "runs"

RUNS_RESULTS_DIR = RESULTS_DIR / "training"


# ============================================================
# GREEDY POLICY EVALUATION
# ============================================================

def evaluate_greedy(

    agent,

    episodes,

    seed_start
):

    env = create_environment(

        max_steps=agent.config.max_steps
    )

    rewards = []

    try:

        for episode in range(episodes):

            observation, _ = env.reset(

                seed=seed_start + episode
            )

            total_reward = 0.0

            for _ in range(agent.config.max_steps):

                state = agent.discretize(
                    observation
                )

                action = agent.select_action(

                    state,

                    explore=False
                )

                observation, reward, terminated, truncated, _ = (

                    env.step(action)
                )

                total_reward += reward

                if terminated or truncated:

                    break

            rewards.append(total_reward)

    finally:

        env.close()

    return rewards


# ============================================================
# AGENT TRAINING
# ============================================================

def train_agent(

    config,

    seed=SEED,

    model_dir=RUNS_MODEL_DIR,

    results_dir=RUNS_RESULTS_DIR,

    validation_interval=VALIDATION_INTERVAL,

    validation_episodes=VALIDATION_EPISODES,

    log_interval=LOG_INTERVAL
):

    model_dir = Path(model_dir)

    results_dir = Path(results_dir)

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    run_name = f"{config.name}_seed_{seed}"

    model_path = model_dir / f"{run_name}.npz"

    history_path = results_dir / f"{run_name}.csv"

    summary_path = results_dir / f"{run_name}_summary.json"

    for path in (

        model_path,

        history_path,

        summary_path
    ):

        if path.exists():

            raise FileExistsError(

                f"Run results already exist: {path}"
            )

    agent = QLearningAgent(

        config,

        seed=seed
    )

    env = create_environment(

        max_steps=config.max_steps
    )

    rewards = []

    rolling_rewards = deque(

        maxlen=ROLLING_WINDOW
    )

    best_validation_mean = -float("inf")

    best_validation_statistics = None

    best_episode = None

    total_steps = 0

    print("\n" + "=" * 70)

    print(f"EXPERIMENT: {config.name.upper()}")

    print("=" * 70)

    print(f"Seed: {seed}")

    print(f"Episodes: {config.episodes}")

    print(f"Maximum steps: {config.max_steps}")

    print(f"Q-table shape: {agent.q_table.shape}")

    print(f"Validation interval: {validation_interval}")

    print("-" * 70)

    start_time = time.perf_counter()

    fieldnames = [

        "episode",

        "reward",

        "rolling_mean",

        "epsilon",

        "mean_absolute_td_error",

        "terminated",

        "truncated",

        "validation_mean",

        "validation_std",

        "best_validation_mean",
    ]

    try:

        with history_path.open(

            "w",

            encoding="utf-8",

            newline=""

        ) as file:

            writer = csv.DictWriter(

                file,

                fieldnames=fieldnames
            )

            writer.writeheader()

            for episode in range(

                1,

                config.episodes + 1
            ):

                observation, _ = env.reset(

                    seed=seed if episode == 1 else None
                )

                state = agent.discretize(

                    observation
                )

                total_reward = 0.0

                absolute_td_error = 0.0

                steps = 0

                terminated = False

                truncated = False

                episode_epsilon = agent.epsilon

                # --------------------------------------------
                # One training episode
                # --------------------------------------------

                for _ in range(config.max_steps):

                    action = agent.select_action(

                        state,

                        explore=True
                    )

                    next_observation, reward, terminated, truncated, _ = (

                        env.step(action)
                    )

                    next_state = agent.discretize(

                        next_observation
                    )

                    td_error = agent.update(

                        state=state,

                        action=action,

                        reward=reward,

                        next_state=next_state,

                        terminated=terminated,

                        truncated=truncated
                    )

                    state = next_state

                    total_reward += reward

                    absolute_td_error += abs(td_error)

                    steps += 1

                    total_steps += 1

                    if terminated or truncated:

                        break

                rewards.append(total_reward)

                rolling_rewards.append(total_reward)

                rolling_mean = (

                    sum(rolling_rewards)

                    / len(rolling_rewards)
                )

                agent.decay_epsilon()

                validation_mean = None

                validation_std = None

                # --------------------------------------------
                # Periodic validation
                # --------------------------------------------

                if (

                    episode % validation_interval == 0

                    or episode == config.episodes
                ):

                    validation_rewards = evaluate_greedy(

                        agent,

                        episodes=validation_episodes,

                        seed_start=VALIDATION_SEED_START
                    )

                    validation_statistics = (

                        calculate_reward_statistics(

                            validation_rewards,

                            max_steps=config.max_steps
                        )
                    )

                    validation_mean = (

                        validation_statistics["mean_reward"]
                    )

                    validation_std = (

                        validation_statistics["std_reward"]
                    )

                    print(

                        f"VALIDATION | "

                        f"Episode {episode:5d} | "

                        f"Mean: {validation_mean:7.2f} | "

                        f"Std: {validation_std:7.2f}"
                    )

                    if validation_mean > best_validation_mean:

                        best_validation_mean = (

                            validation_mean
                        )

                        best_validation_statistics = (

                            validation_statistics
                        )

                        best_episode = episode

                        agent.save(model_path)

                        print(

                            f"Best agent saved: "

                            f"{model_path.name}"
                        )

                # --------------------------------------------
                # Save episode metrics
                # --------------------------------------------

                writer.writerow({

                    "episode": episode,

                    "reward": total_reward,

                    "rolling_mean": rolling_mean,

                    "epsilon": episode_epsilon,

                    "mean_absolute_td_error": (

                        absolute_td_error / steps
                    ),

                    "terminated": int(terminated),

                    "truncated": int(truncated),

                    "validation_mean": validation_mean,

                    "validation_std": validation_std,

                    "best_validation_mean": (

                        best_validation_mean

                        if best_episode is not None

                        else None
                    ),
                })

                if (

                    episode % log_interval == 0

                    or episode == config.episodes
                ):

                    file.flush()

                    print(

                        f"Episode {episode:5d}"

                        f"/{config.episodes} | "

                        f"Reward: {total_reward:6.1f} | "

                        f"Average: {rolling_mean:7.2f} | "

                        f"Epsilon: {agent.epsilon:.4f}"
                    )

    finally:

        env.close()

    elapsed = time.perf_counter() - start_time

    assert np.isfinite(agent.q_table).all()

    assert best_episode is not None

    assert best_validation_statistics is not None

    assert model_path.exists()

    best_agent = QLearningAgent.load(model_path)

    final_statistics = calculate_reward_statistics(

        rewards[-ROLLING_WINDOW:],

        max_steps=config.max_steps
    )

    summary = {

        "experiment": config.name,

        "seed": seed,

        "episodes": config.episodes,

        "training_steps": total_steps,

        "training_seconds": elapsed,

        "best_episode": best_episode,

        "best_validation_mean": best_validation_mean,

        "best_validation_statistics": (

            best_validation_statistics
        ),

        "last_100_statistics": final_statistics,

        "max_training_reward": float(max(rewards)),

        "best_agent_statistics": (

            best_agent.get_statistics()
        ),

        "final_agent_statistics": (

            agent.get_statistics()
        ),

        "model_file": model_path.name,

        "history_file": history_path.name,
    }

    save_json(summary, summary_path)

    print("\n" + "=" * 70)

    print("TRAINING COMPLETED SUCCESSFULLY")

    print("=" * 70)

    print(f"Experiment: {config.name}")

    print(f"Seed: {seed}")

    print(f"Best episode: {best_episode}")

    print(

        f"Best validation mean: "

        f"{best_validation_mean:.2f}"
    )

    print(

        f"Last 100 mean reward: "

        f"{final_statistics['mean_reward']:.2f}"
    )

    print(f"Training steps: {total_steps:,}")

    print(

        f"Training time: "

        f"{format_duration(elapsed)}"
    )

    print(f"Model: {model_path}")

    print(f"History: {history_path}")

    print(f"Summary: {summary_path}")

    print("=" * 70)

    return summary


# ============================================================
# TRAINING SMOKE TEST
# ============================================================

def run_smoke_test():

    print("=" * 65)

    print("Q-LEARNING TRAINING SMOKE TEST")

    print("=" * 65)

    config = replace(

        EXPERIMENTS["original"],

        episodes=30,

        max_steps=100
    )

    with TemporaryDirectory() as directory:

        directory = Path(directory)

        summary = train_agent(

            config=config,

            seed=SEED,

            model_dir=directory / "models",

            results_dir=directory / "results",

            validation_interval=15,

            validation_episodes=5,

            log_interval=5
        )

        model_path = (

            directory

            / "models"

            / summary["model_file"]
        )

        agent = QLearningAgent.load(model_path)

        assert np.any(agent.q_table != 0)

        assert agent.update_count > 0

        assert summary["episodes"] == 30

        assert summary["training_steps"] >= 30

        history_path = (

            directory

            / "results"

            / summary["history_file"]
        )

        with history_path.open(

            "r",

            encoding="utf-8",

            newline=""

        ) as file:

            history = list(
                csv.DictReader(file)
            )

        assert len(history) == 30

        assert all(

            0 < float(row["reward"]) <= 100

            for row in history
        )

        validation_rows = [

            row

            for row in history

            if row["validation_mean"]
        ]

        assert len(validation_rows) == 2

        assert agent.epsilon >= agent.epsilon_min

        # Greedy evaluation must not change Q-values.

        before = agent.q_table.copy()

        evaluate_greedy(

            agent,

            episodes=2,

            seed_start=VALIDATION_SEED_START
        )

        assert np.array_equal(

            before,

            agent.q_table
        )

        print("\nQ-TABLE UPDATE TEST: OK")

        print("TRAINING HISTORY TEST: OK")

        print("VALIDATION SCHEDULE TEST: OK")

        print("MODEL CHECKPOINT TEST: OK")

        print("EVALUATION IMMUTABILITY TEST: OK")

    print("=" * 65)

    print("ALL TRAINING SMOKE TESTS PASSED")

    print("TRAINING MODULE READY")

    print("=" * 65)


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="CartPole Q-learning training"
    )

    parser.add_argument(

        "--smoke",

        action="store_true",

        help="Run a short training smoke test"
    )

    parser.add_argument(

        "--experiment",

        choices=list(EXPERIMENTS.keys()),

        default="original"
    )

    parser.add_argument(

        "--seed",

        type=int,

        default=SEED
    )

    arguments = parser.parse_args()

    if arguments.smoke:

        run_smoke_test()

    else:

        train_agent(

            EXPERIMENTS[arguments.experiment],

            seed=arguments.seed
        )


if __name__ == "__main__":

    main()