"""Exported task folders must keep working after the run folder is moved."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train_mixed import export_models  # noqa: E402


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.models = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


class ExportLinksTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def export(self, run):
        (run / 'action_stats').mkdir(parents=True, exist_ok=True)
        (run / 'action_stats' / 'reacher.json').write_text(json.dumps(dict(mean=[0.0], std=[1.0], ddof=1)))
        cfg = OmegaConf.create({'model': {'embed_dim': 192}})
        export_models(run, _Model(), [cfg], {'tasks': ['reacher']})
        return run / 'exports' / 'reacher' / 'weights_epoch_1.pt'

    def test_weights_survive_moving_the_run(self):
        link = self.export(self.root / 'a' / 'RUN')
        self.assertFalse(os.path.isabs(os.readlink(link)))
        shutil.move(str(self.root / 'a'), str(self.root / 'b'))
        moved = self.root / 'b' / 'RUN' / 'exports' / 'reacher' / 'weights_epoch_1.pt'
        self.assertIn('weight', torch.load(moved, weights_only=True))

    def test_export_replaces_a_dangling_link(self):
        link = self.export(self.root / 'RUN')
        link.unlink()
        link.symlink_to(self.root / 'missing.pt')
        self.export(self.root / 'RUN')
        self.assertTrue(link.exists())


if __name__ == '__main__':
    unittest.main()
