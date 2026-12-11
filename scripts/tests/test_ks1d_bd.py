import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.ks1d_bd import classified_dimension, runs_dir


class PeriodicSourceSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        (self.project / "3").mkdir()
        self.sidecar = self.project / "3/debug_curve_stability_plot.dat"
        self.args = SimpleNamespace(curve=3, point=8, at=68., seeds="unstable-stationary")

    def test_requires_exact_point_and_parameter(self):
        self.sidecar.write_text("7 68 unstable 1 0 0 0 0 0 none 0 0\n"
                                "8 67.99 unstable 0 1 0 0 0 0 none 0 0\n")
        self.assertIsNone(classified_dimension(self.project, self.args))
        with self.sidecar.open("a") as stream:
            stream.write("8 68 unstable 0 1 0 0 0 0 none 0 0\n")
        self.assertEqual(classified_dimension(self.project, self.args), 2)

    def test_conflicting_evidence_blocks_unstable_seed(self):
        self.sidecar.write_text("8 68 stable 0 0 0 0 0 0 none 0 0\n"
                                "8 68 unstable 1 0 0 0 0 0 none 0 0\n")
        with self.assertRaisesRegex(ValueError, "not unambiguously"):
            classified_dimension(self.project, self.args)

    def test_cannot_redirect_periodic_output_to_stationary_tree(self):
        (self.project / "periodic").symlink_to(self.project / "3", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            runs_dir(self.project)
