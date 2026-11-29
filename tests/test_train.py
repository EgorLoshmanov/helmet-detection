from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class TrainTests(unittest.TestCase):
    def test_weight_copies_are_run_specific_unless_shared_publication_is_requested(self):
        script = Path(__file__).resolve().parents[1] / "training" / "train.py"
        spec = importlib.util.spec_from_file_location("train", script)
        train = importlib.util.module_from_spec(spec)
        model = Mock()
        device = SimpleNamespace(is_available=lambda: False)
        modules = {
            "torch": SimpleNamespace(cuda=device, backends=SimpleNamespace(mps=device), __version__="test"),
            "ultralytics": SimpleNamespace(YOLO=Mock(return_value=model), __version__="test"),
            "yaml": SimpleNamespace(safe_load=json.loads),
        }
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(train)

        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            os.chdir(directory)
            try:
                config = Path("config.yaml")
                config.write_text(json.dumps({"model": "model.pt", "data": "data.yaml", "project": "runs"}))
                save_dir = Path("runs/detector2")
                (save_dir / "weights").mkdir(parents=True)
                models = Path("models")
                models.mkdir()
                kinds = ("best", "last")
                for kind in kinds:
                    (save_dir / "weights" / f"{kind}.pt").write_text(f"trained {kind}")
                    (models / f"helmet_detector_{kind}.pt").write_text(f"shared {kind}")
                model.train.return_value = SimpleNamespace(save_dir=save_dir)

                for flags in ([], ["--publish-shared"], ["--smoke", "--publish-shared"]):
                    if "--smoke" in flags:
                        for kind in kinds:
                            (models / f"helmet_detector_detector2_{kind}.pt").unlink()
                            (models / f"helmet_detector_{kind}.pt").write_text(f"shared {kind}")
                    argv = [str(script), "--config", str(config), *flags]
                    with self.subTest(flags=flags), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                        self.assertEqual(train.main(), 0)
                        for kind in kinds:
                            run_weights = models / f"helmet_detector_detector2_{kind}.pt"
                            if "--smoke" in flags:
                                self.assertFalse(run_weights.exists())
                            else:
                                self.assertEqual(run_weights.read_text(), f"trained {kind}")
                            expected = "trained" if flags == ["--publish-shared"] else "shared"
                            self.assertEqual((models / f"helmet_detector_{kind}.pt").read_text(), f"{expected} {kind}")
            finally:
                os.chdir(previous)
