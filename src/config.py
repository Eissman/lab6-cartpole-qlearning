"""Central configuration for the CartPole Q-learning project."""

import math

from dataclasses import dataclass
from pathlib import Path


# ============================================================
# PROJECT INFORMATION
# ============================================================

PROJECT_NAME = "CartPole_QLearning"

LAB_NUMBER = 6

ENV_NAME = "CartPole-v1"

ALGORITHM = "Q-learning"

DEVICE = "cpu"

SEED = 42

SEEDS = (42, 123, 2026)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"

RESULTS_DIR = ROOT_DIR / "results"

ANIMATION_DIR = ROOT_DIR / "animations"


# ============================================================
# ENVIRONMENT SETTINGS
# ============================================================

NUM_OBSERVATIONS = 4

NUM_ACTIONS = 2

MAX_STEPS = 500

TARGET_MEAN_REWARD = 475.0

STATE_NAMES = (

    "Cart position",

    "Cart velocity",

    "Pole angle",

    "Pole angular velocity",
)

ACTION_NAMES = (

    "Left",

    "Right",
)


# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================

EPISODES = 5000

ALPHA = 0.1

GAMMA = 0.99

EPSILON_START = 1.0

EPSILON_MIN = 0.01

EPSILON_DECAY = 0.995

ROLLING_WINDOW = 100

LOG_INTERVAL = 100


# ============================================================
# AGENT EVALUATION
# ============================================================

VALIDATION_INTERVAL = 500

VALIDATION_EPISODES = 20

VALIDATION_SEED_START = 100_000

TEST_EPISODES = 100

TEST_SEED_START = 200_000


# ============================================================
# ANIMATION SETTINGS
# ============================================================

GIF_FRAME_STRIDE = 5

GIF_FRAME_DURATION = 100

GIF_SIZE = (300, 200)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ExperimentConfig:

    name: str

    bins: tuple

    bounds: tuple

    alpha: float = ALPHA

    gamma: float = GAMMA

    epsilon_start: float = EPSILON_START

    epsilon_min: float = EPSILON_MIN

    epsilon_decay: float = EPSILON_DECAY

    episodes: int = EPISODES

    max_steps: int = MAX_STEPS

    @property
    def state_count(self):

        return math.prod(self.bins)

    @property
    def q_table_shape(self):

        return self.bins + (NUM_ACTIONS,)

    @property
    def q_values_count(self):

        return self.state_count * NUM_ACTIONS


# ============================================================
# DISCRETIZATION BOUNDS
# ============================================================

ORIGINAL_BOUNDS = (

    (-4.8, 4.8),

    (-0.5, 0.5),

    (
        -math.radians(24),

        math.radians(24)
    ),

    (
        -math.radians(50),

        math.radians(50)
    ),
)

BALANCED_BOUNDS = (

    (-2.4, 2.4),

    (-2.0, 2.0),

    (
        -math.radians(12),

        math.radians(12)
    ),

    (-2.5, 2.5),
)


# ============================================================
# EXPERIMENTS
# ============================================================

EXPERIMENTS = {

    "original": ExperimentConfig(

        name="original",

        bins=(6, 12, 6, 12),

        bounds=ORIGINAL_BOUNDS
    ),

    "balanced": ExperimentConfig(

        name="balanced",

        bins=(3, 3, 12, 12),

        bounds=BALANCED_BOUNDS
    ),

    "angle_focus": ExperimentConfig(

        name="angle_focus",

        bins=(1, 1, 12, 12),

        bounds=BALANCED_BOUNDS
    ),
}


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def create_directories():

    for directory in (

        MODEL_DIR,

        RESULTS_DIR,

        ANIMATION_DIR
    ):

        directory.mkdir(

            parents=True,

            exist_ok=True
        )


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_experiment(config):

    assert len(config.bins) == NUM_OBSERVATIONS

    assert len(config.bounds) == NUM_OBSERVATIONS

    assert all(

        isinstance(value, int) and value > 0

        for value in config.bins
    )

    for low, high in config.bounds:

        assert math.isfinite(low)

        assert math.isfinite(high)

        assert low < high

    assert 0 < config.alpha <= 1

    assert 0 <= config.gamma <= 1

    assert (

        0 <= config.epsilon_min

        <= config.epsilon_start <= 1
    )

    assert 0 < config.epsilon_decay <= 1

    assert config.episodes > 0

    assert 0 < config.max_steps <= MAX_STEPS


def validate_config():

    assert NUM_ACTIONS == 2

    assert NUM_OBSERVATIONS == 4

    assert len(SEEDS) == len(set(SEEDS))

    assert VALIDATION_INTERVAL > 0

    assert VALIDATION_EPISODES > 0

    assert TEST_EPISODES > 0

    assert (

        VALIDATION_SEED_START

        + VALIDATION_EPISODES

        <= TEST_SEED_START
    )

    for config in EXPERIMENTS.values():

        validate_experiment(config)

    print("ALL CONFIGURATION TESTS PASSED")


# ============================================================
# CONFIGURATION DISPLAY
# ============================================================

def print_config():

    print("=" * 65)

    print("LABORATORY WORK No. 6")

    print("CARTPOLE REINFORCEMENT LEARNING")

    print("=" * 65)

    print(f"Project: {PROJECT_NAME}")

    print(f"Environment: {ENV_NAME}")

    print(f"Algorithm: {ALGORITHM}")

    print(f"Computing device: {DEVICE}")

    print(f"Random seeds: {SEEDS}")

    print("-" * 65)

    print(f"State dimensions: {NUM_OBSERVATIONS}")

    print(f"Actions: {NUM_ACTIONS}")

    print(f"Maximum episode steps: {MAX_STEPS}")

    print(f"Target mean reward: {TARGET_MEAN_REWARD}")

    print("-" * 65)

    print(f"Episodes: {EPISODES}")

    print(f"Alpha: {ALPHA}")

    print(f"Gamma: {GAMMA}")

    print(f"Initial epsilon: {EPSILON_START}")

    print(f"Minimum epsilon: {EPSILON_MIN}")

    print(f"Epsilon decay: {EPSILON_DECAY}")

    print(f"Validation interval: {VALIDATION_INTERVAL}")

    print(f"Validation episodes: {VALIDATION_EPISODES}")

    print(f"Test episodes: {TEST_EPISODES}")

    print("-" * 65)

    print("EXPERIMENT CONFIGURATIONS")

    for name, config in EXPERIMENTS.items():

        print(f"\nExperiment: {name}")

        print(f"Bins: {config.bins}")

        print(f"States: {config.state_count:,}")

        print(f"Q-table shape: {config.q_table_shape}")

        print(f"Q-values: {config.q_values_count:,}")

    total_runs = len(EXPERIMENTS) * len(SEEDS)

    total_episodes = total_runs * EPISODES

    print("\n" + "-" * 65)

    print(f"Experiment configurations: {len(EXPERIMENTS)}")

    print(f"Total training runs: {total_runs}")

    print(f"Total training episodes: {total_episodes:,}")

    print("=" * 65)


if __name__ == "__main__":

    create_directories()

    validate_config()

    print_config()