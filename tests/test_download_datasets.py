import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download_shwd = load("download_shwd")
datasets = sys.modules["_datasets"]


class ForceReplaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "shwd"
        self.output.mkdir()
        self.archive = self.output / "VOC2028.zip"
        with zipfile.ZipFile(self.archive, "w") as bundle:
            bundle.writestr("VOC2028/JPEGImages/000000.jpg", b"image")
            bundle.writestr(
                "VOC2028/Annotations/000000.xml",
                "<annotation><filename>000000.jpg</filename><object><name>hat</name>"
                "</object></annotation>",
            )
        stale = self.output / "VOC2028" / "JPEGImages" / "stale.jpg"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")

    def test_force_keeps_an_archive_stored_in_the_output(self):
        # --keep-archive leaves VOC2028.zip here; rerunning --force on it must not delete it.
        argv = ["download_shwd.py", "--output", str(self.output), "--archive", str(self.archive),
                "--force", "--allow-count-mismatch"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(download_shwd.main(), 0)
        self.assertTrue(self.archive.is_file())
        self.assertFalse((self.output / "VOC2028" / "JPEGImages" / "stale.jpg").exists())
        self.assertTrue((self.output / "VOC2028" / "JPEGImages" / "000000.jpg").is_file())

    def test_missing_archive_leaves_the_output_untouched(self):
        with self.assertRaisesRegex(SystemExit, "Archive not found"):
            datasets.clear_for_replace(self.output, self.output.parent / "missing.zip")
        self.assertTrue((self.output / "VOC2028" / "JPEGImages" / "stale.jpg").exists())

    def test_archive_nested_inside_the_output_is_refused(self):
        nested = self.output / "VOC2028" / "copy.zip"
        nested.write_bytes(self.archive.read_bytes())
        with self.assertRaisesRegex(SystemExit, "move it out"):
            datasets.clear_for_replace(self.output, nested)
        self.assertTrue(nested.is_file())


if __name__ == "__main__":
    unittest.main()
