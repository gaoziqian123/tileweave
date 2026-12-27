"""Check canonical Hexagon sources, flat compatibility links and target isolation."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('tw_pick', 'tw_kernel', 'tw_kernel/steps', 'tw_gen')]
import choice
import formulas
import problems
import serial_front
import whole

EX = ROOT / 'examples'
HEX = EX / 'hexagon'
SCHEDULES = ROOT / 'tw_kernel/steps/schedules'


class HexagonPaths(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(formulas.EX, HEX)
        self.assertEqual(problems.EXAMPLES, HEX)
        self.assertEqual(problems.build(EX), (problems.P, problems.ORIGIN))
        files = sorted(HEX.glob('*.py'))
        self.assertTrue(files)
        for path in files:
            with self.subTest(path=path.name):
                old = EX / path.name
                self.assertEqual(old.read_bytes(), path.read_bytes())
                if old.is_symlink():
                    self.assertEqual(old.resolve(), path)
                for source in (old, path):
                    self.assertEqual(serial_front.schedule_of(source), SCHEDULES / path.name)
                self.assertEqual(problems.lang.abi_of(path), problems.lang.abi_of(old))
                self.assertEqual(choice.program(path), choice.program(old))
                self.assertEqual(whole.family(path), whole.family(old))

    def test_pick(self):
        path = HEX / 'gemm_decode.py'
        self.assertEqual(choice.example_path(path.stem), path)
        with self.assertRaises(choice.ChoiceError):
            choice.example_path(EX / 'ascend' / path.name)
        self.assertTrue(problems.lang.abi_of(path))
        self.assertEqual(whole.shapes_of(path), whole.shapes_of(EX / path.name))
        self.assertEqual(choice.names(path, 'v81'), choice.names(EX / path.name, 'v81'))

    def test_no_cross_target_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'examples/ascend/gemm_decode.py'
            own = path.parent / 'schedules' / path.name
            own.parent.mkdir(parents=True)
            path.touch()
            self.assertEqual(serial_front.schedule_of(path), own)
            self.assertFalse(problems.lang.abi_of(path))
            own.write_text('BLOCK_ABI = {"local": {}}\n')
            self.assertEqual(serial_front.schedule_of(path), own)
            self.assertEqual(problems.lang.abi_of(path), {'local': {}})


if __name__ == '__main__':
    unittest.main()
