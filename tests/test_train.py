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


SCRIPT = Path(__file__).resolve().parents[1] / "training" / "train.py"


def load_train(model=None, cuda=False, mps=False):
    spec = importlib.util.spec_from_file_location("train", SCRIPT)
    train = importlib.util.module_from_spec(spec)
    modules = {
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                                 backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
                                 __version__="test"),
        "ultralytics": SimpleNamespace(YOLO=Mock(return_value=model or Mock()), __version__="test"),
        "yaml": SimpleNamespace(safe_load=json.loads),
    }
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(train)
    return train


class TrainTests(unittest.TestCase):
    def test_device_zero_from_yaml_is_not_auto(self):
        without_cuda = load_train()
        self.assertEqual(without_cuda.select_device(None), "cpu")
        self.assertEqual(without_cuda.select_device("auto"), "cpu")
        self.assertEqual(without_cuda.select_device("cpu"), "cpu")
        for requested in (0, "0", "cuda", "0,1"):
            with self.subTest(requested=requested), self.assertRaisesRegex(SystemExit, "CUDA was requested"):
                without_cuda.select_device(requested)
        with_cuda = load_train(cuda=True)
        self.assertEqual(with_cuda.select_device(0), 0)
        self.assertEqual(with_cuda.select_device("1"), 1)
        self.assertEqual(with_cuda.select_device("cuda"), 0)
        self.assertEqual(with_cuda.select_device("0,1"), "0,1")

    def test_weight_copies_are_run_specific_unless_shared_publication_is_requested(self):
        script = SCRIPT
        model = Mock()
        train = load_train(model)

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
