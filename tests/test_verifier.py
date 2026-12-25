"""Regression tests for the offline evidence verifier."""
from pathlib import Path
import tempfile
import hashlib
import unittest

import numpy as np

from scripts.verify import ROOT, STUDY, check_arrays, check_table, generated, inventory, check_manifest


class EvidenceVerification(unittest.TestCase):
    def test_full_or_supplement_inventory(self):
        weights, tables, traces = inventory()
        self.assertEqual(len(weights), 26)
        self.assertEqual(len(tables), 20)
        self.assertEqual(len(traces), 84)

    def test_missing_evidence_and_partial_actors_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "configs").mkdir()
            for name in ("study.json", "prices.json"):
                (root / "configs" / name).write_text(
                    (ROOT / "configs" / name).read_text(encoding="utf8"), encoding="utf8"
                )
            with self.assertRaisesRegex(FileNotFoundError, "effects.csv"):
                generated(root)
            actor = root / STUDY / "raw/w0-11.npz"
            actor.parent.mkdir(parents=True)
            actor.touch()
            with self.assertRaisesRegex(ValueError, "Incomplete actor set"):
                generated(root)

    def test_manifest_verifies_archive_and_rejects_damage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(check_manifest(root), 0)
            content = b"recorded result"
            file = root / "result.csv"
            file.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            manifest = root / "SHA256SUMS.txt"
            manifest.write_text(f"{digest}  result.csv\n", encoding="utf8")
            self.assertEqual(check_manifest(root), 1)
            file.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_manifest(root)
            manifest.write_text(f"{digest}  ../result.csv\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Malformed"):
                check_manifest(root)

    def test_tables_reject_missing_rows_or_modified_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            left, right = [Path(folder) / name for name in ("a.csv", "b.csv")]
            left.write_text("seed,value\n11,1.0\n12,2.0\n", encoding="utf8")
            right.write_text("seed,value\n11,1.0000001\n12,2.0\n", encoding="utf8")
            self.assertFalse(check_table(left, right))
            right.write_text("seed,value\n11,1.0\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                check_table(left, right)
            right.write_text("seed,VALUE\n11,1.0\n12,2.0\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Header"):
                check_table(left, right)

    def test_arrays_reject_broadcast_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            left, right = [Path(folder) / name for name in ("a.npz", "b.npz")]
            np.savez(left, values=np.ones((2, 4)))
            np.savez(right, values=np.ones((1, 4)))
            with self.assertRaisesRegex(ValueError, "Shape or dtype"):
                check_arrays(left, right)
            np.savez(right, values=np.ones((2, 4), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Shape or dtype"):
                check_arrays(left, right)
            np.savez(right, values=np.ones((2, 4)))
            self.assertTrue(check_arrays(left, right))
            np.savez(left, values=np.array([np.nan]))
            np.savez(right, values=np.array([np.nan]))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                check_arrays(left, right)


if __name__ == "__main__":
    unittest.main()

