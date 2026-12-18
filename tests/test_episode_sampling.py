"""The default evaluation sampler should only read the two index columns."""
import unittest
from unittest.mock import Mock, call

import numpy as np

from eval.episode_sampling import sample_episode_starts


class EpisodeSamplingTest(unittest.TestCase):
    def test_matches_seeded_starts_from_index_columns(self):
        # Interleaved, non-contiguous IDs. Episode 7 is too short, and
        # episode 42 has exactly one valid start at this goal offset.
        episodes = np.array([9, 42, 7, 9, 42, 9, 7, 42, 9, 9, 9])
        steps = np.array([0, 5, 0, 1, 6, 2, 1, 7, 3, 4, 5])
        valid = np.array([0, 1, 3, 5, 8])
        for name in ("episode_idx", "ep_idx"):
            for seed in (0, 1, 42):
                with self.subTest(name=name, seed=seed):
                    columns = {name: episodes, "step_idx": steps}
                    dataset = Mock(spec=["column_names", "get_col_data"])
                    dataset.column_names = list(columns)
                    dataset.get_col_data.side_effect = columns.__getitem__

                    actual = sample_episode_starts(
                        dataset, np.random.default_rng(seed), num_eval=3, goal_offset_steps=2
                    )

                    # Match the population and row order of the released evaluator.
                    draw = np.random.default_rng(seed).choice(len(valid) - 1, size=3, replace=False)
                    rows = np.sort(valid[draw])
                    np.testing.assert_array_equal(actual[0], episodes[rows])
                    np.testing.assert_array_equal(actual[1], steps[rows])
                    self.assertCountEqual(dataset.get_col_data.call_args_list, [call(name), call("step_idx")])
