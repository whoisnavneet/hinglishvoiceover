import tempfile
import unittest
from pathlib import Path
from editor.edition_storage import edition_paths, archive_ready, write_canonical, CANONICAL_FILES

class EditionStorageTests(unittest.TestCase):
    def test_new_edition_separates_working_state(self):
        with tempfile.TemporaryDirectory() as t:
            n,d=edition_paths("2027-01-01",Path(t))
            self.assertEqual(n,Path(t)/"news"/"2027-01-01")
            self.assertEqual(d,Path(t)/"production-state"/"2027-01-01")
            self.assertFalse(archive_ready(n))
    def test_legacy_active_state_not_reset(self):
        with tempfile.TemporaryDirectory() as t:
            n,d=edition_paths("2026-12-29",Path(t))
            n.mkdir(parents=True); (n/"narration.json").write_text("{}")
            self.assertEqual(edition_paths("2026-12-29",Path(t)),(n,n))
    def test_canonical_exactly_three_and_no_diagnostics(self):
        with tempfile.TemporaryDirectory() as t:
            n,d=edition_paths("2027-01-01",Path(t))
            p=d/"production";p.mkdir(parents=True)
            for name in CANONICAL_FILES: (p/name).write_bytes(name.encode())
            (p/"state.json").write_text("{}")
            (p/"diagnostic.json").write_text("{}")
            write_canonical(n,p)
            self.assertEqual(sorted(x.name for x in n.iterdir()),sorted(CANONICAL_FILES))
            self.assertTrue(archive_ready(n))
            for name in CANONICAL_FILES: self.assertEqual((n/name).read_bytes(),(p/name).read_bytes())
    def test_incomplete_handoff_leaves_archive_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            n,d=edition_paths("2027-01-01",Path(t))
            p=d/"production";p.mkdir(parents=True)
            (p/"script.txt").write_text("script")
            with self.assertRaises(ValueError):write_canonical(n,p)
            self.assertFalse(n.exists())
    def test_invalid_date_rejected(self):
        with self.assertRaises(ValueError):edition_paths("../private")
if __name__=="__main__":unittest.main()
