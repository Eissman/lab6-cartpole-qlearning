"""Comparative experiments for CartPole Q-learning."""

import shutil
import time

import numpy as np
import pandas as pd

from src.config import (
    EXPERIMENTS,
    SEEDS,
    MODEL_DIR,
    RESULTS_DIR,
    TARGET_MEAN_REWARD,
)

from src.agent import QLearningAgent
from src.train import train_agent
from src.utils import load_json, save_json, format_duration


RUNS_MODEL_DIR = MODEL_DIR / "runs"
RUNS_RESULTS_DIR = RESULTS_DIR / "training"

RUNS_CSV = RESULTS_DIR / "experiment_runs.csv"
SUMMARY_CSV = RESULTS_DIR / "experiment_summary.csv"

BEST_MODEL_PATH = MODEL_DIR / "best_agent.npz"
SELECTED_AGENT_PATH = RESULTS_DIR / "selected_agent.json"


def get_run_paths(experiment, seed):
    """Return paths associated with a training run."""

    name = f"{experiment}_seed_{seed}"

    return (
        RUNS_MODEL_DIR / f"{name}.npz",
        RUNS_RESULTS_DIR / f"{name}.csv",
        RUNS_RESULTS_DIR / f"{name}_summary.json",
    )


def validate_completed_run(config, seed):
    """Validate saved training results."""

    model_path, history_path, summary_path = get_run_paths(
        config.name, seed
    )

    for path in (model_path, history_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    summary = load_json(summary_path)
    history = pd.read_csv(history_path)
    agent = QLearningAgent.load(model_path)

    if summary["experiment"] != config.name:
        raise ValueError("Experiment name mismatch.")

    if int(summary["seed"]) != seed:
        raise ValueError("Seed mismatch.")

    if len(history) != config.episodes:
        raise ValueError("Incomplete training history.")

    expected_episodes = np.arange(1, config.episodes + 1)

    if not np.array_equal(
        history["episode"].to_numpy(),
        expected_episodes,
    ):
        raise ValueError("Invalid episode numbering.")

    if agent.q_table.shape != config.q_table_shape:
        raise ValueError("Invalid Q-table shape.")

    if not np.isfinite(agent.q_table).all():
        raise ValueError("Non-finite Q-values detected.")

    if agent.config.name != config.name:
        raise ValueError("Saved agent configuration mismatch.")

    if agent.seed != seed:
        raise ValueError("Saved agent seed mismatch.")

    if not history["reward"].between(
        0, config.max_steps
    ).all():
        raise ValueError("Invalid episode rewards.")

    validation_rewards = history["validation_mean"].dropna()

    if validation_rewards.empty:
        raise ValueError("No validation results found.")

    if not np.isclose(
        validation_rewards.max(),
        summary["best_validation_mean"],
    ):
        raise ValueError("Best validation reward mismatch.")

    best_episode = int(summary["best_episode"])

    best_row = history.loc[
        history["episode"] == best_episode
    ]

    if len(best_row) != 1:
        raise ValueError("Invalid best episode.")

    if not np.isclose(
        best_row["validation_mean"].iloc[0],
        summary["best_validation_mean"],
    ):
        raise ValueError("Best checkpoint metric mismatch.")

    print(
        f"RUN VALIDATION: {config.name}, "
        f"seed={seed} - OK"
    )

    return summary


def run_single_experiment(config, seed):
    """Train one agent or reuse a completed training run."""

    paths = get_run_paths(config.name, seed)
    existing = [path.exists() for path in paths]

    if all(existing):
        print(
            f"Completed run found: "
            f"{config.name}, seed={seed}"
        )

        return validate_completed_run(config, seed)

    if any(existing):
        raise RuntimeError(
            f"Incomplete saved run: {config.name}, "
            f"seed={seed}. Back up its files "
            "before retraining."
        )

    train_agent(
        config=config,
        seed=seed,
        model_dir=RUNS_MODEL_DIR,
        results_dir=RUNS_RESULTS_DIR,
    )

    return validate_completed_run(config, seed)


def build_run_record(config, seed, summary):
    """Convert training results into a comparison record."""

    statistics = summary["best_agent_statistics"]

    return {
        "experiment": config.name,
        "seed": seed,
        "bins": str(config.bins),
        "states": config.state_count,
        "q_values": config.q_values_count,
        "episodes": summary["episodes"],
        "best_episode": summary["best_episode"],
        "best_validation_mean": summary[
            "best_validation_mean"
        ],
        "best_validation_std": summary[
            "best_validation_statistics"
        ]["std_reward"],
        "last_100_mean": summary[
            "last_100_statistics"
        ]["mean_reward"],
        "max_training_reward": summary[
            "max_training_reward"
        ],
        "training_steps": summary["training_steps"],
        "training_seconds": summary["training_seconds"],
        "state_coverage_percent": statistics[
            "state_coverage_percent"
        ],
        "state_action_coverage_percent": statistics[
            "state_action_coverage_percent"
        ],
        "target_reached": (
            summary["best_validation_mean"]
            >= TARGET_MEAN_REWARD
        ),
    }


def summarize_experiments(runs):
    """Aggregate results across independent random seeds."""

    records = []

    for name, config in EXPERIMENTS.items():

        group = runs.loc[
            runs["experiment"] == name
        ]

        rewards = group[
            "best_validation_mean"
        ].to_numpy(dtype=float)

        records.append({
            "experiment": name,
            "bins": str(config.bins),
            "states": config.state_count,
            "q_values": config.q_values_count,
            "runs": len(group),
            "mean_validation_reward": float(
                np.mean(rewards)
            ),
            "std_validation_reward": float(
                np.std(rewards)
            ),
            "min_validation_reward": float(
                np.min(rewards)
            ),
            "max_validation_reward": float(
                np.max(rewards)
            ),
            "mean_last_100_reward": float(
                group["last_100_mean"].mean()
            ),
            "mean_state_coverage": float(
                group["state_coverage_percent"].mean()
            ),
            "mean_training_seconds": float(
                group["training_seconds"].mean()
            ),
            "successful_runs": int(
                group["target_reached"].sum()
            ),
        })

    result = pd.DataFrame(records)

    return result.sort_values(
        by=[
            "mean_validation_reward",
            "std_validation_reward",
            "experiment",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def select_best_agent(runs, summary):
    """Select the configuration and agent using validation only."""

    best_experiment = str(
        summary.iloc[0]["experiment"]
    )

    candidates = runs.loc[
        runs["experiment"] == best_experiment
    ]

    candidates = candidates.sort_values(
        by=["best_validation_mean", "seed"],
        ascending=[False, True],
    )

    best = candidates.iloc[0]
    best_seed = int(best["seed"])

    model_path, _, _ = get_run_paths(
        best_experiment,
        best_seed,
    )

    shutil.copy2(model_path, BEST_MODEL_PATH)

    selected = {
        "experiment": best_experiment,
        "seed": best_seed,
        "best_episode": int(best["best_episode"]),
        "best_validation_mean": float(
            best["best_validation_mean"]
        ),
        "best_validation_std": float(
            best["best_validation_std"]
        ),
        "configuration_mean_validation_reward": float(
            summary.iloc[0]["mean_validation_reward"]
        ),
        "configuration_std_validation_reward": float(
            summary.iloc[0]["std_validation_reward"]
        ),
        "bins": list(
            EXPERIMENTS[best_experiment].bins
        ),
        "states": int(best["states"]),
        "q_values": int(best["q_values"]),
        "target_mean_reward": TARGET_MEAN_REWARD,
        "target_reached": bool(best["target_reached"]),
        "source_model": f"models/runs/{model_path.name}",
        "model_file": "models/best_agent.npz",
        "selection_metric": "validation_mean_reward",
    }

    save_json(selected, SELECTED_AGENT_PATH)

    original_agent = QLearningAgent.load(model_path)
    selected_agent = QLearningAgent.load(BEST_MODEL_PATH)

    if not np.array_equal(
        original_agent.q_table,
        selected_agent.q_table,
    ):
        raise ValueError("Selected Q-table mismatch.")

    print("BEST MODEL COPY TEST: OK")

    return selected


def validate_experiment_results(runs, summary):
    """Validate experiment completeness and consistency."""

    expected_runs = len(EXPERIMENTS) * len(SEEDS)

    if len(runs) != expected_runs:
        raise ValueError("Incorrect number of training runs.")

    if runs.duplicated(
        subset=["experiment", "seed"]
    ).any():
        raise ValueError("Duplicate training runs detected.")

    expected_pairs = {
        (name, seed)
        for name in EXPERIMENTS
        for seed in SEEDS
    }

    actual_pairs = set(
        zip(runs["experiment"], runs["seed"])
    )

    if actual_pairs != expected_pairs:
        raise ValueError("Experiment configuration mismatch.")

    if len(summary) != len(EXPERIMENTS):
        raise ValueError("Incorrect number of configurations.")

    print("EXPERIMENT COUNT TEST: OK")
    print("SEED INDEPENDENCE TEST: OK")
    print("EXPERIMENT COMPLETENESS TEST: OK")


def run_experiments():
    """Execute all configured comparative experiments."""

    RUNS_MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RUNS_RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    start = time.perf_counter()

    total_runs = len(EXPERIMENTS) * len(SEEDS)
    total_episodes = sum(
        config.episodes * len(SEEDS)
        for config in EXPERIMENTS.values()
    )

    print("=" * 70)
    print("CARTPOLE Q-LEARNING COMPARATIVE EXPERIMENTS")
    print("=" * 70)
    print(f"Configurations: {len(EXPERIMENTS)}")
    print(f"Random seeds: {SEEDS}")
    print(f"Training runs: {total_runs}")
    print(f"Training episodes: {total_episodes:,}")
    print(f"Target mean reward: {TARGET_MEAN_REWARD}")
    print("=" * 70)

    records = []
    run_number = 0

    for name, config in EXPERIMENTS.items():

        for seed in SEEDS:

            run_number += 1

            print()
            print("=" * 70)
            print(
                f"RUN {run_number}/{total_runs}: "
                f"{name.upper()}, SEED {seed}"
            )
            print("=" * 70)

            result = run_single_experiment(
                config, seed
            )

            records.append(
                build_run_record(
                    config, seed, result
                )
            )

    runs = pd.DataFrame(records)

    summary = summarize_experiments(runs)

    validate_experiment_results(runs, summary)

    runs.to_csv(
        RUNS_CSV,
        index=False,
        float_format="%.8f",
    )

    summary.to_csv(
        SUMMARY_CSV,
        index=False,
        float_format="%.8f",
    )

    selected = select_best_agent(runs, summary)

    elapsed = time.perf_counter() - start

    print()
    print("=" * 70)
    print("INDIVIDUAL TRAINING RESULTS")
    print("=" * 70)

    columns = [
        "experiment",
        "seed",
        "best_episode",
        "best_validation_mean",
        "last_100_mean",
        "target_reached",
    ]

    print(
        runs[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print()
    print("=" * 70)
    print("CONFIGURATION COMPARISON")
    print("=" * 70)

    columns = [
        "experiment",
        "states",
        "mean_validation_reward",
        "std_validation_reward",
        "successful_runs",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print()
    print("=" * 70)
    print("SELECTED BEST AGENT")
    print("=" * 70)

    print(
        f"Experiment: {selected['experiment']}"
    )
    print(f"Seed: {selected['seed']}")
    print(f"Bins: {selected['bins']}")
    print(f"States: {selected['states']}")
    print(f"Best episode: {selected['best_episode']}")

    print(
        "Best validation mean: "
        f"{selected['best_validation_mean']:.2f}"
    )

    print(
        "Configuration mean validation reward: "
        f"{selected['configuration_mean_validation_reward']:.2f}"
    )

    print(
        f"Target reached: {selected['target_reached']}"
    )

    print(f"Total time: {format_duration(elapsed)}")

    print()
    print(f"Run results: {RUNS_CSV}")
    print(f"Experiment summary: {SUMMARY_CSV}")
    print(f"Selected agent: {SELECTED_AGENT_PATH}")
    print(f"Best model: {BEST_MODEL_PATH}")

    print("=" * 70)
    print("ALL COMPARATIVE EXPERIMENTS COMPLETED")
    print("EXPERIMENT MODULE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    run_experiments()