import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import config  # noqa: E402
from card_fees.paths import ROOT  # noqa: E402


class ConfigTests(unittest.TestCase):
    def load_with(self, old: str, new: str) -> config.Settings:
        """Load a copy of the real file with one line changed."""
        text = (ROOT / "config.yaml").read_text(encoding="utf-8")
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
            return config.load_settings(path)

    def test_changed_value_is_read(self):
        settings = self.load_with("cutoff: 4", "cutoff: 6")
        self.assertEqual(settings.dual_pricing.cutoff, 6)

    def test_misspelled_setting_fails(self):
        with self.assertRaises(TypeError):
            self.load_with("shuffles:", "shuffle:")

    def test_impossible_period_fails(self):
        with self.assertRaises(ValueError):
            self.load_with("end: 2025-09-30", "end: 2025-03-31")


if __name__ == "__main__":
    unittest.main()
