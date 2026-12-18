"""evaluate.py must load the checkpoint it was given, even from a reused work folder."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import stage_inputs  # noqa: E402


class EvaluateLinksTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.data = self.root / 'datasets'
        self.data.mkdir()
        (self.data / 'reacher.h5').write_bytes(b'h5')

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def checkpoint(self, name, weights):
        path = self.root / name
        path.mkdir()
        (path / 'weights_epoch_1.pt').write_bytes(weights)
        (path / 'config.yaml').write_text(f'name: {name}\n')
        return path

    def test_reused_work_folder_loads_the_new_checkpoint(self):
        cache = self.root / 'results' / 'reacher_direct_seed0' / 'cache'
        stage_inputs(self.checkpoint('seed3072', b'A'), self.data, cache)
        stage_inputs(self.checkpoint('seed3073', b'B'), self.data, cache)
        policy = cache / 'checkpoints' / 'model'
        self.assertEqual((policy / 'weights_epoch_1.pt').read_bytes(), b'B')
        self.assertIn('seed3073', (policy / 'config.json').read_text())

    def test_default_output_inside_checkpoint_has_no_link_loop(self):
        ckpt = self.checkpoint('reacher', b'A')
        work = ckpt / 'eval_direct_seed0'
        work.mkdir()
        stage_inputs(ckpt, self.data, work / 'cache')
        policy = work / 'cache' / 'checkpoints' / 'model'
        self.assertEqual(sorted(p.name for p in policy.iterdir()),
                         ['config.json', 'config.yaml', 'weights_epoch_1.pt'])

    def test_moved_data_dir_is_relinked(self):
        cache = self.root / 'work' / 'cache'
        stage_inputs(self.checkpoint('c', b'A'), self.data, cache)
        moved = self.root / 'moved'
        shutil.move(str(self.data), str(moved))
        stage_inputs(self.root / 'c', moved, cache)
        link = cache / 'datasets' / 'dmc' / 'reacher_random.h5'
        self.assertEqual(os.readlink(link), str((moved / 'reacher.h5').resolve()))


if __name__ == '__main__':
    unittest.main()
