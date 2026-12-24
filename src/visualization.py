"""Visualization and animation of CartPole experiments."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from PIL import Image, ImageDraw

from src.config import (
    EXPERIMENTS,
    SEEDS,
    MODEL_DIR,
    RESULTS_DIR,
    ANIMATION_DIR,
    MAX_STEPS,
    TARGET_MEAN_REWARD,
    GIF_FRAME_STRIDE,
    GIF_FRAME_DURATION,
    GIF_SIZE,
)

from src.agent import QLearningAgent
from src.environment import create_environment
from src.utils import save_json


COLORS = {
    "original": "#E76F51",
    "balanced": "#457B9D",
    "angle_focus": "#2A9D8F",
}

DEMO_SEED = 300000

GENERATED_IMAGES = []

sns.set_theme(
    style="whitegrid",
    context="notebook",
)


def save_figure(fig, filename):
    """Save a figure and register its path."""

    path = RESULTS_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    GENERATED_IMAGES.append(path)

    print(f"Saved: {path}")

    return path


def load_training_histories():
    """Load all nine training histories."""

    histories = {}

    for name in EXPERIMENTS:

        histories[name] = {}

        for seed in SEEDS:

            path = (
                RESULTS_DIR
                / "training"
                / f"{name}_seed_{seed}.csv"
            )

            history = pd.read_csv(path)

            assert len(history) == (
                EXPERIMENTS[name].episodes
            )

            histories[name][seed] = history

    print("TRAINING HISTORIES VALIDATION: OK")

    return histories


def plot_training_curves(histories):
    """Plot rolling training rewards."""

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 12),
        sharex=True,
        sharey=True,
    )

    for ax, name in zip(axes, EXPERIMENTS):

        curves = []

        for seed, history in histories[name].items():

            ax.plot(
                history["episode"],
                history["rolling_mean"],
                alpha=0.35,
                linewidth=0.9,
                label=f"Seed {seed}",
            )

            curves.append(
                history["rolling_mean"].to_numpy()
            )

        mean_curve = np.mean(
            np.asarray(curves),
            axis=0,
        )

        episodes = histories[name][
            SEEDS[0]
        ]["episode"]

        ax.plot(
            episodes,
            mean_curve,
            color=COLORS[name],
            linewidth=2.2,
            label="Mean across seeds",
        )

        ax.axhline(
            TARGET_MEAN_REWARD,
            linestyle="--",
            color="black",
            linewidth=1,
            label="Target reward",
        )

        ax.set_title(
            f"{name.replace('_', ' ').title()} "
            f"- {EXPERIMENTS[name].state_count:,} states"
        )

        ax.set_ylabel("Mean reward (last 100)")
        ax.set_ylim(0, MAX_STEPS + 20)
        ax.legend(loc="lower right")

    axes[-1].set_xlabel("Training episode")

    fig.suptitle(
        "Q-learning training curves",
        fontsize=17,
        fontweight="bold",
    )

    save_figure(
        fig,
        "training_curves.png",
    )


def plot_validation_curves(histories):
    """Compare greedy validation rewards."""

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for name in EXPERIMENTS:

        validation_curves = []

        for seed in SEEDS:

            history = histories[name][seed]

            validation = history.dropna(
                subset=["validation_mean"]
            )

            validation_curves.append(
                validation[
                    "validation_mean"
                ].to_numpy()
            )

            ax.plot(
                validation["episode"],
                validation["validation_mean"],
                color=COLORS[name],
                alpha=0.15,
                linewidth=1,
            )

        values = np.asarray(validation_curves)

        mean = values.mean(axis=0)
        std = values.std(axis=0)

        episodes = histories[name][
            SEEDS[0]
        ].dropna(
            subset=["validation_mean"]
        )["episode"].to_numpy()

        ax.plot(
            episodes,
            mean,
            color=COLORS[name],
            linewidth=2.2,
            marker="o",
            label=name,
        )

        ax.fill_between(
            episodes,
            np.clip(mean - std, 0, MAX_STEPS),
            np.clip(mean + std, 0, MAX_STEPS),
            color=COLORS[name],
            alpha=0.12,
        )

    ax.axhline(
        TARGET_MEAN_REWARD,
        color="black",
        linestyle="--",
        label="Target reward",
    )

    ax.set_title(
        "Greedy validation performance",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean validation reward")
    ax.set_ylim(0, MAX_STEPS + 20)
    ax.legend()

    save_figure(
        fig,
        "validation_curves.png",
    )


def plot_epsilon_schedule(histories):
    """Visualize exploration decay."""

    history = histories["original"][SEEDS[0]]

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.plot(
        history["episode"],
        history["epsilon"],
        color="#6D597A",
        linewidth=2,
    )

    ax.axhline(
        EXPERIMENTS["original"].epsilon_min,
        color="#E76F51",
        linestyle="--",
        label="Minimum epsilon",
    )

    ax.set_title(
        "Epsilon-greedy exploration schedule",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel("Training episode")
    ax.set_ylabel("Epsilon")
    ax.set_ylim(0, 1.05)

    ax.legend()

    save_figure(
        fig,
        "epsilon_schedule.png",
    )


def plot_test_comparison():
    """Compare independent evaluation results."""

    summary = pd.read_csv(
        RESULTS_DIR
        / "test_configuration_summary.csv"
    )

    comparison = pd.read_csv(
        RESULTS_DIR
        / "test_comparison.csv"
    )

    episodes = pd.read_csv(
        RESULTS_DIR
        / "test_episode_rewards.csv"
    )

    baseline = float(
        comparison.loc[
            comparison["experiment"] == "random",
            "mean_reward",
        ].iloc[0]
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    ax = axes[0]

    names = summary["experiment"].tolist()

    values = summary[
        "mean_test_reward"
    ].to_numpy()

    deviations = summary[
        "std_test_reward"
    ].to_numpy()

    bars = ax.bar(
        names,
        values,
        color=[COLORS[name] for name in names],
        yerr=deviations,
        capsize=5,
        width=0.6,
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 18 if value > 100 else value + 8,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontweight="bold",
            color="white" if value > 100 else "black",
        )

    ax.axhline(
        baseline,
        color="gray",
        linestyle=":",
        label=f"Random baseline: {baseline:.2f}",
    )

    ax.axhline(
        TARGET_MEAN_REWARD,
        color="black",
        linestyle="--",
        label="Target reward",
    )

    ax.set_title("Configuration comparison")
    ax.set_ylabel("Mean test reward")
    ax.set_ylim(0, MAX_STEPS + 30)
    ax.legend(loc="upper left")

    ax = axes[1]

    random_rewards = episodes.loc[
        episodes["experiment"] == "random"
    ]

    trained_rewards = episodes.loc[
        episodes["selected"] == True
    ]

    ax.plot(
        random_rewards["episode"],
        random_rewards["reward"],
        color="#E76F51",
        linewidth=1.5,
        label="Random policy",
    )

    ax.plot(
        trained_rewards["episode"],
        trained_rewards["reward"],
        color="#2A9D8F",
        linewidth=2,
        label="Trained Q-learning",
    )

    ax.set_title("Paired independent test episodes")
    ax.set_xlabel("Test episode")
    ax.set_ylabel("Episode reward")
    ax.set_ylim(0, MAX_STEPS + 30)
    ax.legend()

    fig.suptitle(
        "Independent test evaluation",
        fontsize=17,
        fontweight="bold",
    )

    save_figure(
        fig,
        "test_comparison.png",
    )


def plot_q_table():
    """Visualize the learned Q-values and greedy policy."""

    agent = QLearningAgent.load(
        MODEL_DIR / "best_agent.npz"
    )

    bins = agent.config.bins

    position_index = bins[0] // 2
    velocity_index = bins[1] // 2

    values = agent.q_table[
        position_index,
        velocity_index,
        :,
        :,
        :,
    ]

    advantage = (
        values[:, :, 1]
        - values[:, :, 0]
    )

    policy = np.argmax(
        values,
        axis=-1,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    sns.heatmap(
        advantage,
        cmap="coolwarm",
        center=0,
        ax=axes[0],
        cbar_kws={
            "label": "Q(right) - Q(left)"
        },
    )

    axes[0].set_title("Action value difference")
    axes[0].set_xlabel("Angular velocity bin")
    axes[0].set_ylabel("Pole angle bin")

    sns.heatmap(
        policy,
        cmap=["#457B9D", "#E76F51"],
        vmin=0,
        vmax=1,
        annot=True,
        fmt="d",
        cbar=False,
        linewidths=0.3,
        ax=axes[1],
    )

    axes[1].set_title(
        "Greedy policy: 0 = Left, 1 = Right"
    )

    axes[1].set_xlabel("Angular velocity bin")
    axes[1].set_ylabel("Pole angle bin")

    fig.suptitle(
        f"Learned policy: {agent.config.name}, "
        f"seed {agent.seed}\n"
        f"Position bin {position_index}, "
        f"velocity bin {velocity_index}",
        fontsize=16,
        fontweight="bold",
    )

    save_figure(
        fig,
        "q_table_heatmap.png",
    )


def make_frame(env, title, step, reward):
    """Render a labeled CartPole frame."""

    array = env.render()

    frame = Image.fromarray(array).convert("RGB")

    frame = frame.resize(
        GIF_SIZE,
        Image.Resampling.LANCZOS,
    )

    draw = ImageDraw.Draw(frame)

    draw.rectangle(
        (0, 0, frame.width, 32),
        fill="white",
    )

    draw.text(
        (6, 3),
        title,
        fill="black",
    )

    draw.text(
        (6, 17),
        f"Step: {step} | Reward: {reward:.0f}",
        fill="black",
    )

    return frame


def create_animation(
    agent,
    filename,
    title,
    seed=DEMO_SEED,
):
    """Create an animated GIF of one complete episode."""

    env = create_environment(
        render_mode="rgb_array",
        max_steps=MAX_STEPS,
    )

    frames = []
    total_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    original_table = (
        agent.q_table.copy()
        if agent is not None
        else None
    )

    rng = np.random.default_rng(
        seed + 1000000
    )

    try:
        observation, _ = env.reset(seed=seed)

        frames.append(
            make_frame(
                env,
                title,
                steps,
                total_reward,
            )
        )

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
                step % GIF_FRAME_STRIDE == 0
                or terminated
                or truncated
                or step == MAX_STEPS
            ):

                frames.append(
                    make_frame(
                        env,
                        title,
                        steps,
                        total_reward,
                    )
                )

            if terminated or truncated:
                break

    finally:
        env.close()

    path = ANIMATION_DIR / filename

    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=GIF_FRAME_DURATION,
        loop=0,
        optimize=True,
    )

    if agent is not None:

        assert np.array_equal(
            original_table,
            agent.q_table,
        )

    with Image.open(path) as image:

        frame_count = image.n_frames

        assert image.format == "GIF"
        assert image.size == tuple(GIF_SIZE)
        assert frame_count > 1

    print(f"Saved: {path}")
    print(f"Episode reward: {total_reward:.0f}")
    print(f"Episode steps: {steps}")
    print(f"GIF frames: {frame_count}")
    print(
        f"File size: "
        f"{path.stat().st_size / 1024:.2f} KB"
    )

    print("ANIMATION VALIDATION: OK")

    return {
        "policy": title,
        "seed": seed,
        "reward": total_reward,
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "frames": frame_count,
        "file": f"animations/{filename}",
    }


def validate_images():
    """Verify all generated PNG files."""

    print()
    print("-" * 70)
    print("VISUALIZATION FILE VALIDATION")
    print("-" * 70)

    for path in GENERATED_IMAGES:

        assert path.is_file()
        assert path.stat().st_size > 0

        with Image.open(path) as image:

            assert image.format == "PNG"

            image.verify()

        size = path.stat().st_size / 1024

        print(
            f"{path.name}: {size:.2f} KB - OK"
        )

    assert len(GENERATED_IMAGES) == 5

    print("ALL FIGURES VERIFIED")


def run_visualization():
    """Generate all experiment figures and animations."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ANIMATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    GENERATED_IMAGES.clear()

    print("=" * 70)
    print("CARTPOLE RESULTS VISUALIZATION")
    print("=" * 70)

    histories = load_training_histories()

    print()
    print("[1/7] Training curves...")
    plot_training_curves(histories)

    print()
    print("[2/7] Validation curves...")
    plot_validation_curves(histories)

    print()
    print("[3/7] Epsilon schedule...")
    plot_epsilon_schedule(histories)

    print()
    print("[4/7] Test comparison...")
    plot_test_comparison()

    print()
    print("[5/7] Q-table visualization...")
    plot_q_table()

    print()
    print("[6/7] Random policy animation...")

    random_demo = create_animation(
        agent=None,
        filename="cartpole_random.gif",
        title="Random policy",
    )

    print()
    print("[7/7] Trained agent animation...")

    agent = QLearningAgent.load(
        MODEL_DIR / "best_agent.npz"
    )

    trained_demo = create_animation(
        agent=agent,
        filename="cartpole_trained.gif",
        title="Trained Q-learning",
    )

    save_json(
        {
            "demo_seed": DEMO_SEED,
            "random": random_demo,
            "trained": trained_demo,
        },
        RESULTS_DIR / "demo_summary.json",
    )

    validate_images()

    print()
    print("=" * 70)
    print("VISUALIZATION SUMMARY")
    print("=" * 70)
    print(f"Generated figures: {len(GENERATED_IMAGES)}")
    print("Generated animations: 2")

    print(
        f"Random demonstration reward: "
        f"{random_demo['reward']:.0f}"
    )

    print(
        f"Trained demonstration reward: "
        f"{trained_demo['reward']:.0f}"
    )

    print("=" * 70)
    print("ALL VISUALIZATION TESTS PASSED")
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    run_visualization()