"""Continuous state discretization for tabular Q-learning."""

import math

import numpy as np

from src.config import (

    EXPERIMENTS,

    NUM_OBSERVATIONS,

    STATE_NAMES,
)


# ============================================================
# STATE DISCRETIZER
# ============================================================

class StateDiscretizer:

    def __init__(self, config):

        self.config = config

        self.bins = tuple(config.bins)

        self.bounds = tuple(config.bounds)

        self.scales = tuple(

            bins / (high - low)

            for bins, (low, high)

            in zip(self.bins, self.bounds)
        )

    @property
    def state_count(self):

        return math.prod(self.bins)

    @property
    def q_table_shape(self):

        return self.config.q_table_shape

    def discretize(self, state):
        """Convert a continuous state to discrete indices."""

        if len(state) != NUM_OBSERVATIONS:

            raise ValueError(

                "State must contain four observations."
            )

        indices = []

        for value, (low, high), bins, scale in zip(

            state,

            self.bounds,

            self.bins,

            self.scales
        ):

            value = float(value)

            if not math.isfinite(value):

                raise ValueError(

                    "State contains a non-finite value."
                )

            if bins == 1 or value <= low:

                index = 0

            elif value >= high:

                index = bins - 1

            else:

                index = int(

                    (value - low) * scale
                )

                index = max(

                    0,

                    min(index, bins - 1)
                )

            indices.append(index)

        return tuple(indices)

    def is_valid_state(self, discrete_state):

        if len(discrete_state) != NUM_OBSERVATIONS:

            return False

        return all(

            isinstance(index, (int, np.integer))

            and 0 <= index < bins

            for index, bins in zip(

                discrete_state,

                self.bins
            )
        )

    def get_bin_edges(self):

        return [

            np.linspace(

                low,

                high,

                bins + 1
            )

            for bins, (low, high) in zip(

                self.bins,

                self.bounds
            )
        ]


# ============================================================
# DISCRETIZATION DESCRIPTION
# ============================================================

def print_discretization_info(discretizer):

    print("\n" + "=" * 65)

    print(

        f"Experiment: {discretizer.config.name}"
    )

    print("=" * 65)

    print(f"Bins: {discretizer.bins}")

    print(f"Discrete states: {discretizer.state_count:,}")

    print(f"Q-table shape: {discretizer.q_table_shape}")

    print("-" * 65)

    for name, bins, bounds in zip(

        STATE_NAMES,

        discretizer.bins,

        discretizer.bounds
    ):

        low, high = bounds

        width = (high - low) / bins

        print(

            f"{name:<24} "

            f"bins={bins:>2} "

            f"range=[{low:.3f}, {high:.3f}] "

            f"width={width:.3f}"
        )


# ============================================================
# DISCRETIZATION TESTS
# ============================================================

def run_discretization_tests():

    print("=" * 65)

    print("STATE DISCRETIZATION TESTS")

    print("=" * 65)

    for config in EXPERIMENTS.values():

        discretizer = StateDiscretizer(config)

        print_discretization_info(

            discretizer
        )

        # Lower boundary test

        low_values = [

            low for low, high in config.bounds
        ]

        low_state = discretizer.discretize(

            low_values
        )

        assert low_state == (0, 0, 0, 0)

        print("LOWER BOUNDARY TEST: OK")

        # Upper boundary test

        high_values = [

            high for low, high in config.bounds
        ]

        high_state = discretizer.discretize(

            high_values
        )

        expected_high = tuple(

            bins - 1

            for bins in config.bins
        )

        assert high_state == expected_high

        print("UPPER BOUNDARY TEST: OK")

        # Boundary clipping test

        assert discretizer.discretize(

            [-1000.0] * 4

        ) == (0, 0, 0, 0)

        assert discretizer.discretize(

            [1000.0] * 4

        ) == expected_high

        print("BOUNDARY CLIPPING TEST: OK")

        # Center state test

        center = discretizer.discretize(

            [0.0, 0.0, 0.0, 0.0]
        )

        assert discretizer.is_valid_state(center)

        print(f"Zero state indices: {center}")

        print("CENTER STATE TEST: OK")

        # Random state validation

        generator = np.random.default_rng(42)

        for _ in range(1000):

            state = generator.uniform(

                low=-10,

                high=10,

                size=4
            )

            indices = discretizer.discretize(

                state
            )

            assert discretizer.is_valid_state(

                indices
            )

        print("RANDOM STATE VALIDATION: OK")

        # Bin edge validation

        for edges, bins in zip(

            discretizer.get_bin_edges(),

            config.bins
        ):

            assert len(edges) == bins + 1

            assert np.all(np.diff(edges) > 0)

        print("BIN EDGE TEST: OK")

        # One-bin dimensions

        for dimension, bins in enumerate(

            config.bins
        ):

            if bins == 1:

                for value in [-100, 0, 100]:

                    state = [0.0] * 4

                    state[dimension] = value

                    indices = discretizer.discretize(

                        state
                    )

                    assert indices[dimension] == 0

        print("SINGLE BIN HANDLING TEST: OK")

    # Invalid state test

    discretizer = StateDiscretizer(

        EXPERIMENTS["original"]
    )

    for invalid_state in (

        [1.0, 2.0],

        [0.0, float("nan"), 0.0, 0.0],

        [0.0, float("inf"), 0.0, 0.0],
    ):

        try:

            discretizer.discretize(invalid_state)

        except ValueError:

            pass

        else:

            raise AssertionError(

                "Invalid state was accepted."
            )

    print("\nINVALID STATE TEST: OK")

    print("=" * 65)

    print("ALL DISCRETIZATION TESTS PASSED")

    print("DISCRETIZATION MODULE COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    run_discretization_tests()