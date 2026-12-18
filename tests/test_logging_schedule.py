"""Spectral diagnostics must be computed on steps that reach metrics.jsonl."""
import unittest

from src.protocol import logging_schedule


class LoggingScheduleTest(unittest.TestCase):
    def test_four_task_run(self):
        steps = 22_782
        schedule = [logging_schedule(i, 0, steps, 50) for i in range(steps)]
        logged = [i for i, (write, _) in enumerate(schedule, 1) if write]
        spectra = [i for i, (_, probe) in enumerate(schedule, 1) if probe]
        self.assertEqual(logged, [1, *range(50, steps, 50), steps])
        self.assertEqual(spectra, [1, *range(500, steps, 500), steps])

    def test_resume_and_non_divisor_interval(self):
        # Resume after step 497. Step 500 must be written even with log_every=60.
        schedule = {i + 1: logging_schedule(i, 497, 543, 60) for i in range(497, 543)}
        self.assertEqual([i for i, (write, _) in schedule.items() if write], [498, 500, 540, 543])
        self.assertEqual([i for i, (_, probe) in schedule.items() if probe], [498, 500, 543])

    def test_single_step(self):
        self.assertEqual(logging_schedule(0, 0, 1, 50), (True, True))
