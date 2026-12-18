"""The SADL demand reference D(0) must follow the batch shape of each call."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'model'))
from collapse_study import CanonicalCapacityMatching  # noqa: E402
from module import SIGReg  # noqa: E402


def sadl():
    return CanonicalCapacityMatching(SIGReg(knots=17, num_proj=64), output_weight=0.015, bridge_weight=0.01,
                                     ridge=1e-3, snr=9.0, mode='reference_excitation_free_energy',
                                     demand_alpha=0.5)


def batch(size, frames=4, dim=16):
    h = torch.randn(size, frames, dim) * 0.05 + 3.0
    z = torch.randn(frames, size, dim)
    return h, z


class CollapseReferenceTest(unittest.TestCase):
    def test_sigreg_reference_scales_with_batch(self):
        regularizer = SIGReg(knots=17, num_proj=64)
        small = regularizer(torch.zeros(4, 16, 16))
        large = regularizer(torch.zeros(4, 64, 16))
        torch.testing.assert_close(large, 4 * small)

    def test_reference_is_recomputed_when_batch_changes(self):
        torch.manual_seed(3072)
        reused = sadl()
        reused(*batch(64))
        h, z = batch(16)
        torch.manual_seed(1)
        after_change = reused(h, z)
        torch.manual_seed(1)
        fresh = sadl()(h, z)
        for key in ('output_collapse_reference', 'external_demand', 'target_capacity', 'loss'):
            torch.testing.assert_close(after_change[key], fresh[key], msg=key)

    def test_reference_is_reused_for_the_same_shape(self):
        torch.manual_seed(3072)
        regularizer = sadl()
        first = regularizer(*batch(32))['output_collapse_reference'].clone()
        second = regularizer(*batch(32))['output_collapse_reference']
        torch.testing.assert_close(first, second)


if __name__ == '__main__':
    unittest.main()
