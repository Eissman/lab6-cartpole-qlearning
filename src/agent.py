"""Tabular Q-learning agent for CartPole-v1."""

import json
import math

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.config import (
    EXPERIMENTS,
    ExperimentConfig,
    NUM_ACTIONS,
    SEED,
    validate_experiment,
)

from src.discretization import StateDiscretizer


# ============================================================
# Q-LEARNING AGENT
# ============================================================

class QLearningAgent:

    def __init__(self, config, seed=SEED):

        validate_experiment(config)

        self.config = config
        self.seed = int(seed)

        self.discretizer = StateDiscretizer(
            config
        )

        self.rng = np.random.default_rng(
            self.seed
        )

        self.alpha = config.alpha
        self.gamma = config.gamma

        self.epsilon = config.epsilon_start

        self.epsilon_min = config.epsilon_min

        self.epsilon_decay = config.epsilon_decay

        self.q_table = np.zeros(
            config.q_table_shape,
            dtype=np.float64
        )

        self.visit_counts = np.zeros(
            config.q_table_shape,
            dtype=np.int64
        )

        self.update_count = 0


    # ========================================================
    # STATE DISCRETIZATION
    # ========================================================

    def discretize(self, state):

        return self.discretizer.discretize(
            state
        )


    # ========================================================
    # ACTION SELECTION
    # ========================================================

    def select_action(self, state, explore=True):
        """Select an action using epsilon-greedy exploration."""

        if not self.discretizer.is_valid_state(state):

            raise ValueError("Invalid discrete state.")

        if explore:

            if self.rng.random() < self.epsilon:

                return int(
                    self.rng.integers(NUM_ACTIONS)
                )

        values = self.q_table[state]

        # Break equal-value ties randomly during training.

        if explore and values[0] == values[1]:

            return int(
                self.rng.integers(NUM_ACTIONS)
            )

        # Deterministic greedy action during evaluation.

        return int(
            values[1] > values[0]
        )


    # ========================================================
    # Q-LEARNING UPDATE
    # ========================================================

    def update(

        self,

        state,

        action,

        reward,

        next_state,

        terminated=False,

        truncated=False
    ):
        """Update a Q-value using one transition."""

        if not self.discretizer.is_valid_state(state):

            raise ValueError("Invalid current state.")

        if not self.discretizer.is_valid_state(next_state):

            raise ValueError("Invalid next state.")

        if action not in range(NUM_ACTIONS):

            raise ValueError("Invalid action.")

        if not math.isfinite(reward):

            raise ValueError("Invalid reward.")

        index = state + (int(action),)

        current_q = self.q_table[index]

        # True termination removes future rewards.
        # Time-limit truncation still permits bootstrapping.

        if terminated:

            target = float(reward)

        else:

            next_values = self.q_table[next_state]

            best_next_q = max(
                next_values[0],
                next_values[1]
            )

            target = (

                reward

                + self.gamma * best_next_q
            )

        td_error = target - current_q

        self.q_table[index] = (

            current_q

            + self.alpha * td_error
        )

        self.visit_counts[index] += 1

        self.update_count += 1

        return float(td_error)


    # ========================================================
    # EPSILON DECAY
    # ========================================================

    def decay_epsilon(self):

        self.epsilon = max(

            self.epsilon_min,

            self.epsilon * self.epsilon_decay
        )

        return self.epsilon


    # ========================================================
    # Q-TABLE STATISTICS
    # ========================================================

    def get_statistics(self):

        visited_states = int(

            np.count_nonzero(

                self.visit_counts.sum(axis=-1)
            )
        )

        visited_actions = int(

            np.count_nonzero(
                self.visit_counts
            )
        )

        total_states = self.config.state_count

        total_q_values = self.q_table.size

        return {

            "experiment": self.config.name,

            "seed": self.seed,

            "epsilon": float(self.epsilon),

            "total_states": total_states,

            "visited_states": visited_states,

            "state_coverage_percent": (

                visited_states

                / total_states

                * 100
            ),

            "total_q_values": total_q_values,

            "visited_state_action_pairs": visited_actions,

            "state_action_coverage_percent": (

                visited_actions

                / total_q_values

                * 100
            ),

            "update_count": self.update_count,

            "min_q_value": float(
                self.q_table.min()
            ),

            "max_q_value": float(
                self.q_table.max()
            ),

            "mean_q_value": float(
                self.q_table.mean()
            ),

            "q_table_memory_bytes": int(
                self.q_table.nbytes
            ),
        }


    # ========================================================
    # AGENT SAVING
    # ========================================================

    def save(self, path):
        """Save the complete agent in compressed NPZ format."""

        path = Path(path)

        path.parent.mkdir(

            parents=True,

            exist_ok=True
        )

        metadata = {

            "schema_version": 1,

            "config": asdict(self.config),

            "seed": self.seed,

            "epsilon": self.epsilon,

            "update_count": self.update_count,

            "rng_state": self.rng.bit_generator.state,
        }

        with path.open("wb") as file:

            np.savez_compressed(

                file,

                q_table=self.q_table,

                visit_counts=self.visit_counts,

                metadata=np.array(
                    json.dumps(metadata)
                )
            )

        return path


    # ========================================================
    # AGENT LOADING
    # ========================================================

    @classmethod
    def load(cls, path):

        path = Path(path)

        with np.load(

            path,

            allow_pickle=False

        ) as data:

            metadata = json.loads(

                data["metadata"].item()
            )

            if metadata["schema_version"] != 1:

                raise ValueError(
                    "Unsupported model format."
                )

            config_data = metadata["config"]

            config_data["bins"] = tuple(
                config_data["bins"]
            )

            config_data["bounds"] = tuple(

                tuple(bounds)

                for bounds in config_data["bounds"]
            )

            config = ExperimentConfig(
                **config_data
            )

            agent = cls(

                config=config,

                seed=metadata["seed"]
            )

            q_table = np.array(

                data["q_table"],

                dtype=np.float64
            )

            visit_counts = np.array(

                data["visit_counts"],

                dtype=np.int64
            )

            if q_table.shape != config.q_table_shape:

                raise ValueError(
                    "Invalid Q-table shape."
                )

            if visit_counts.shape != q_table.shape:

                raise ValueError(
                    "Invalid visit count shape."
                )

            if not np.isfinite(q_table).all():

                raise ValueError(
                    "Non-finite Q-values."
                )

            if np.any(visit_counts < 0):

                raise ValueError(
                    "Invalid visit counts."
                )

            agent.q_table = q_table

            agent.visit_counts = visit_counts

            agent.epsilon = float(
                metadata["epsilon"]
            )

            agent.update_count = int(
                metadata["update_count"]
            )

            if not (

                agent.epsilon_min

                <= agent.epsilon

                <= config.epsilon_start
            ):

                raise ValueError(
                    "Invalid saved epsilon."
                )

            if (

                agent.update_count

                != int(visit_counts.sum())
            ):

                raise ValueError(
                    "Invalid update count."
                )

            agent.rng.bit_generator.state = (

                metadata["rng_state"]
            )

        return agent


# ============================================================
# AGENT TESTS
# ============================================================

def run_agent_tests():

    print("=" * 65)

    print("Q-LEARNING AGENT TESTS")

    print("=" * 65)

    config = EXPERIMENTS["original"]

    agent = QLearningAgent(config)

    assert agent.q_table.shape == (

        6, 12, 6, 12, 2
    )

    assert np.all(agent.q_table == 0)

    print(f"Q-table shape: {agent.q_table.shape}")

    print(f"Q-values: {agent.q_table.size:,}")

    print("Q-TABLE INITIALIZATION TEST: OK")

    # Greedy action selection

    state = (0, 0, 0, 0)

    next_state = (1, 1, 1, 1)

    agent.q_table[state] = [1.0, 5.0]

    assert agent.select_action(

        state,

        explore=False

    ) == 1

    print("GREEDY ACTION TEST: OK")

    # Epsilon-greedy exploration

    agent.epsilon = 1.0

    actions = {

        agent.select_action(

            state,

            explore=True
        )

        for _ in range(100)
    }

    assert actions == {0, 1}

    print("EPSILON-GREEDY TEST: OK")

    # Standard Q-learning update

    agent.q_table[state] = [0.0, 0.0]

    agent.q_table[next_state] = [3.0, 5.0]

    agent.update(

        state,

        action=0,

        reward=1.0,

        next_state=next_state
    )

    expected_q = (

        config.alpha

        * (1.0 + config.gamma * 5.0)
    )

    assert math.isclose(

        agent.q_table[state + (0,)],

        expected_q
    )

    print(

        f"Calculated Q-value: "

        f"{agent.q_table[state + (0,)]:.6f}"
    )

    print(f"Expected Q-value: {expected_q:.6f}")

    print("Q-LEARNING UPDATE TEST: OK")

    # True terminal transition

    agent.q_table[state + (0,)] = 0.0

    agent.update(

        state,

        action=0,

        reward=1.0,

        next_state=next_state,

        terminated=True
    )

    assert math.isclose(

        agent.q_table[state + (0,)],

        config.alpha
    )

    print("TERMINAL UPDATE TEST: OK")

    # Time-limit truncation

    agent.q_table[state + (0,)] = 0.0

    agent.update(

        state,

        action=0,

        reward=1.0,

        next_state=next_state,

        terminated=False,

        truncated=True
    )

    assert math.isclose(

        agent.q_table[state + (0,)],

        expected_q
    )

    print("TRUNCATED UPDATE TEST: OK")

    # Exploration decay

    initial_epsilon = agent.epsilon

    agent.decay_epsilon()

    assert agent.epsilon < initial_epsilon

    for _ in range(5000):

        agent.decay_epsilon()

    assert agent.epsilon == agent.epsilon_min

    print(f"Final epsilon: {agent.epsilon}")

    print("EPSILON DECAY TEST: OK")

    # Model serialization

    with TemporaryDirectory() as directory:

        path = Path(directory) / "agent.npz"

        agent.save(path)

        restored = QLearningAgent.load(path)

        assert np.array_equal(

            agent.q_table,

            restored.q_table
        )

        assert np.array_equal(

            agent.visit_counts,

            restored.visit_counts
        )

        assert restored.epsilon == agent.epsilon

        assert restored.config == agent.config

        assert restored.update_count == agent.update_count

        assert (

            restored.rng.bit_generator.state

            == agent.rng.bit_generator.state
        )

    print("MODEL SAVE AND LOAD TEST: OK")

    # Statistics

    statistics = agent.get_statistics()

    assert statistics["visited_states"] == 1

    assert statistics["update_count"] == 3

    assert (

        0 <= statistics["state_coverage_percent"]

        <= 100
    )

    print("AGENT STATISTICS TEST: OK")

    # All experiment configurations

    for name, config in EXPERIMENTS.items():

        model = QLearningAgent(config)

        assert (

            model.q_table.shape

            == config.q_table_shape
        )

        assert model.q_table.size == (

            config.q_values_count
        )

        print(f"EXPERIMENT {name.upper()}: OK")

    print("=" * 65)

    print("ALL Q-LEARNING AGENT TESTS PASSED")

    print("AGENT MODULE COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    run_agent_tests()