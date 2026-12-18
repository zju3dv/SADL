"""The packed reduction must reproduce per-task counts and five metric sums."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from engine import pack_task_metrics


class TaskMetricsTest(unittest.TestCase):
    def test_sum_across_uneven_shards(self):
        generator = torch.Generator().manual_seed(3072)
        for tasks, ids in [(1, [0] * 256), (4, [2, 0, 0, 3, 0, 2, 3])]:
            with self.subTest(tasks=tasks):
                ids = torch.tensor(ids)
                values = torch.randn(len(ids), 5, generator=generator)
                # Include an empty rank and a task absent from some or all shards.
                parts = [slice(0, 1), slice(1, 4), slice(4, None), slice(0, 0)]
                packed = sum(pack_task_metrics(ids[s], values[s], tasks) for s in parts)
                self.assertEqual(packed.dtype, torch.float32)
                torch.testing.assert_close(packed[:, 0].long(), torch.bincount(ids, minlength=tasks))
                for task in range(tasks):
                    torch.testing.assert_close(packed[task, 1:], values[ids == task].sum(0))

    def test_nonfinite_metric_is_local_to_its_task(self):
        values = torch.ones(2, 5)
        values[0, 1] = float('nan')
        packed = pack_task_metrics(torch.tensor([0, 1]), values, 2)
        self.assertTrue(torch.isnan(packed[0, 2]))
        torch.testing.assert_close(packed[1], torch.ones(6))
