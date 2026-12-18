"""Sample goal-reaching evaluation starts from the dataset index columns."""
import numpy as np


def sample_episode_starts(dataset, rng, num_eval, goal_offset_steps):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")

    # Group by stored ID without assuming dense IDs or contiguous episode rows.
    episodes, groups = np.unique(episode_idx, return_inverse=True)
    last_step = np.zeros(len(episodes), dtype=np.int64)
    np.maximum.at(last_step, groups, step_idx)
    max_start = last_step - goal_offset_steps
    valid_indices = np.flatnonzero(step_idx <= max_start[groups])
    print(len(valid_indices), "valid starting points found for evaluation.")

    # Keep the released protocol's sampling range and order for seed parity.
    draw = rng.choice(len(valid_indices) - 1, size=num_eval, replace=False)
    rows = np.sort(valid_indices[draw])
    print(rows)
    return episode_idx[rows], step_idx[rows]
