import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "export" / "infer_rknn.py"


class FakeRKNNLite:
    NPU_CORE_0 = 1

    def load_rknn(self, path):
        return 0

    def init_runtime(self, core_mask):
        return 0

    def inference(self, inputs, data_format):
        # Distinct images give distinct outputs, so a mix-up is visible.
        return [np.full((1, 6, 8400), inputs[0].mean(), np.float32)]

    def release(self):
        pass


def load_infer_rknn():
    spec = importlib.util.spec_from_file_location("infer_rknn", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    stub = SimpleNamespace(RKNNLite=FakeRKNNLite)
    with patch.dict(sys.modules, {"rknnlite": SimpleNamespace(api=stub), "rknnlite.api": stub}):
        spec.loader.exec_module(module)
    return module


class InferRknnTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "model.rknn"
        self.model.write_bytes(b"model")
        self.infer_rknn = load_infer_rknn()

    def run_main(self, images):
        argv = [str(SCRIPT), "--model", str(self.model), "--output-dir", str(self.root / "out"),
                "--warmup", "0", "--repeats", "1", "--images", *map(str, images)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            return self.infer_rknn.main()

    def image(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((32, 32, 3), value, np.uint8))
        return path

    def test_images_sharing_a_stem_keep_separate_outputs(self):
        self.assertEqual(self.run_main([self.image("a.png", 0), self.image("a.jpg", 255)]), 0)
        report = json.loads((self.root / "out" / "inference.json").read_text())
        outputs = {record["image"]: record["output"] for record in report["images"]}
        self.assertEqual(outputs, {"a.png": "a.png.npz", "a.jpg": "a.jpg.npz"})
        means = {name: float(np.load(self.root / "out" / output)["output_0"].mean())
                 for name, output in outputs.items()}
        self.assertLess(means["a.png"], means["a.jpg"])

    def test_repeated_file_names_are_rejected(self):
        images = [self.image("one/a.png", 0), self.image("two/a.png", 255)]
        with self.assertRaisesRegex(SystemExit, "unique: a.png"):
            self.run_main(images)
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
