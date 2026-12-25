"""Test exclusions independently of Git and the ZIP writer."""
import unittest

from scripts.package import eligible


class SupplementaryArchive(unittest.TestCase):
    def test_preserve_traces_and_exclude_fitted_weights(self):
        for name in (
            "results/study/raw/w0.25-11.npz",
            "results/prices/raw/w0-15.npz",
            "results/study/stable/w0.25-11.npz",
            "results/budget/raw/w0.25-11.npz",
            "results/randomisation/raw/w0.25-11.npz",
            "results/minimum/raw/minimum-11.npz",
            "paper/study.tex",
            "figures/font.ttf",
            "src/.env",
            "src/../README.md",
            "/README.md",
            "",
        ):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))
        for name in (
            "README.md",
            "results/study/raw/eval-w0.25-11.npz",
            "results/prices/raw/regional-w0-15.npz",
            "results/study/raw/w0-11.json",
            "vendor/LICENSE",
            "scripts/package.py",
        ):
            with self.subTest(name=name):
                self.assertTrue(eligible(name))


if __name__ == "__main__":
    unittest.main()
