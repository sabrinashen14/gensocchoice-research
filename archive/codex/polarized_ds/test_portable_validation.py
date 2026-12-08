"""Ensure relocation preserves a precise, bounded source mapping."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_results import resolve_source


class SourceRelocationTests(unittest.TestCase):
    def test_relocates_only_the_dataset_relative_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "Campus protests" / "people.csv"
            target.parent.mkdir()
            target.write_text("original bytes")
            recorded = "/unavailable/project/polarized-issues-data/Campus protests/people.csv"
            self.assertEqual(resolve_source(recorded, root), target)
            with self.assertRaises(FileNotFoundError):
                resolve_source(recorded.replace("Campus protests", "Other issue"), root)

    def test_rejects_escape_and_ambiguous_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for recorded in ["/unavailable/unrecognized/people.csv",
                             "/unavailable/polarized-issues-data/polarized-issues-data/people.csv"]:
                with self.assertRaises(ValueError):
                    resolve_source(recorded, root)
            with self.assertRaises(FileNotFoundError):
                resolve_source("/unavailable/polarized-issues-data/../outside.csv", root)


if __name__ == "__main__":
    unittest.main()
