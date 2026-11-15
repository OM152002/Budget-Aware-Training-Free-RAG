"""Tests for the read-only report preflight command."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from analysis.check_report_assets import check_assets


def setup_assets(root):
    figures = root / "analysis" / "figures"
    tables = root / "analysis" / "tables"
    figures.mkdir(parents=True)
    tables.mkdir(parents=True)
    for i in range(1, 6):
        (figures / f"F{i}.png").write_bytes(b"\x89PNG\r\n\x1a\nimage")
        (figures / f"F{i}.pdf").write_bytes(b"%PDF-1.7\nfigure")
        (figures / f"F{i}_data.csv").write_text("x,y\n1,2\n")
    for i in range(1, 7):
        (tables / f"T{i}.csv").write_text("method,recall\nM5,0.3\n")
        (tables / f"T{i}.md").write_text("| Method | Recall |\n|---|---|\n| M5 | 0.3 |\n")
    for folder, prefix, count, ext in ((figures, "F", 5, "_data.csv"), (tables, "T", 6, ".csv")):
        outputs = {f"{prefix}{i}{ext}": hashlib.sha256((folder / f"{prefix}{i}{ext}").read_bytes()).hexdigest()
                   for i in range(1, count + 1)}
        name = "figures" if prefix == "F" else "tables"
        (folder / f"{name}_manifest.json").write_text(json.dumps({"outputs_sha256": outputs}))
        (folder / f"{name}_validation.json").write_text(json.dumps({"ALL_PASS": True, "check": {"PASS": True}}))
    return figures, tables


class ReportAssetChecks(unittest.TestCase):
    def test_complete_inventory_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_assets(root)
            self.assertEqual(check_assets(root), [])

    def test_missing_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            issues = check_assets(Path(tmp))
            self.assertTrue(any("F1.png" in item for item in issues))
            self.assertTrue(any("T6.md" in item for item in issues))
            self.assertTrue(any("figures_manifest.json" in item for item in issues))

    def test_empty_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            figures, _ = setup_assets(root)
            (figures / "F1_data.csv").write_text("x,y\n")
            self.assertTrue(any("no data rows" in item for item in check_assets(root)))

    def test_modified_output_breaks_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, tables = setup_assets(root)
            (tables / "T3.csv").write_text("method,recall\nM5,0.99\n")
            self.assertTrue(any("T3.csv: SHA-256 mismatch" in item for item in check_assets(root)))

    def test_reported_validation_failure_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            figures, _ = setup_assets(root)
            (figures / "figures_validation.json").write_text('{"ALL_PASS": false}')
            self.assertTrue(any("validation did not pass" in item for item in check_assets(root)))


if __name__ == "__main__":
    unittest.main()
