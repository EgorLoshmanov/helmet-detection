import contextlib
import importlib.util
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_dataset", SCRIPT)
prepare_dataset = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare_dataset
SPEC.loader.exec_module(prepare_dataset)


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def source(self, name, priority):
        root = self.root / name
        for directory in ("images", "annotations"):
            (root / directory).mkdir(parents=True)
        return {
            "name": name,
            "enabled": True,
            "priority": priority,
            "images": str(root / "images"),
            "annotations": str(root / "annotations"),
            "class_map": {"helmet": "helmet", "ignored": None},
        }

    def annotation(self, source, filename, label="helmet", xmax=8):
        objects = ""
        if label is not None:
            objects = (
                f"<object><name>{label}</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
                f"<xmax>{xmax}</xmax><ymax>8</ymax></bndbox></object>"
            )
        path = Path(source["annotations"]) / f"{Path(filename).stem}.xml"
        path.write_text(
            f"<annotation><filename>{filename}</filename>"
            "<size><width>24</width><height>16</height></size>"
            f"{objects}</annotation>",
            encoding="utf-8",
        )
        return Path(source["images"]) / filename

    def assemble(self, *sources, perceptual=False, overwrite=False):
        config = self.root / "sources.yaml"
        config.write_text(
            json.dumps(
                {
                    "target_classes": {0: "helmet"},
                    "sources": sources,
                    "dedup": {"perceptual": perceptual, "max_distance": 0},
                }
            ),
            encoding="utf-8",
        )
        argv = [
            str(SCRIPT),
            "--config", str(config),
            "--output-root", str(self.root / "output"),
            "--dataset-yaml", str(self.root / "dataset.yaml"),
            "--reports-dir", str(self.root / "reports"),
            "--preview-count", "0",
        ] + (["--overwrite"] if overwrite else [])
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(prepare_dataset.main(), 0)
        return json.loads(
            (self.root / "reports" / "dataset_v2_audit.json").read_text(encoding="utf-8")
        )

    def test_lower_priority_exact_duplicates_of_dropped_records_are_audited(self):
        high = self.source("high", priority=10)
        low = self.source("low", priority=0)
        for index, (reason, label, xmax) in enumerate(
            (
                ("ignored_only", "ignored", 8),
                ("negative", None, 8),
                ("all_boxes_invalid", "helmet", 1),
            )
        ):
            image = self.annotation(high, f"{reason}.png", label, xmax)
            Image.new("L", (24, 16), index).save(image)
            shutil.copyfile(image, self.annotation(low, f"duplicate-{reason}.png"))
        Image.new("L", (24, 16), 255).save(self.annotation(low, "unique.png"))

        report = self.assemble(low, high)
        reasons = {"ignored_only": 1, "negative": 1, "all_boxes_invalid": 1}
        self.assertEqual(report["dropped_images"], {f"high:{key}": 1 for key in reasons})
        self.assertEqual(report["dedup"]["removed_by_kind"], {"exact": 3})
        self.assertEqual(report["dedup"]["removed_by_kept_drop_reason"], reasons)
        for duplicate in report["dedup"]["examples"]:
            self.assertEqual(duplicate["kept_source"], "high")
            self.assertEqual(duplicate["kept_file"], f"{duplicate['kept_drop_reason']}.png")
        self.assertEqual(report["images_total"], 1)

    def test_dropped_record_claims_perceptual_matches(self):
        high = self.source("high", priority=10)
        low = self.source("low", priority=0)
        dropped = self.annotation(high, "ignore.png", label="ignored")
        duplicate = self.annotation(low, "reencoded.png")
        image = Image.new("L", (24, 16))
        image.putdata([250 - x * 10 for _ in range(16) for x in range(24)])
        image.save(dropped)
        image.save(duplicate, compress_level=0)
        self.assertNotEqual(dropped.read_bytes(), duplicate.read_bytes())
        Image.new("L", (24, 16), 255).save(self.annotation(low, "unique.png"))

        report = self.assemble(low, high, perceptual=True)
        self.assertEqual(report["dedup"]["removed_by_kind"], {"perceptual": 1})
        self.assertEqual(report["dedup"]["removed_by_kept_drop_reason"], {"ignored_only": 1})
        self.assertEqual(report["images_total"], 1)

    def test_dropped_record_does_not_displace_a_labelled_copy_in_its_own_source(self):
        high = self.source("high", priority=10)
        low = self.source("low", priority=0)
        image = Image.new("L", (24, 16))
        image.putdata([x * 10 for _ in range(16) for x in range(24)])
        # File order puts the unlabelled copy first; keep_negatives is off.
        image.save(self.annotation(high, "a_empty.png", label=None))
        shutil.copyfile(self.root / "high" / "images" / "a_empty.png",
                        self.annotation(high, "b_labelled.png"))
        shutil.copyfile(self.root / "high" / "images" / "a_empty.png",
                        self.annotation(low, "twin.png"))

        report = self.assemble(low, high, perceptual=True)
        self.assertEqual(report["dropped_images"], {"high:negative": 1})
        self.assertEqual(report["images_total"], 1)
        duplicate, = report["dedup"]["examples"]
        self.assertEqual((duplicate["source"], duplicate["kind"]), ("low", "exact"))
        self.assertEqual(duplicate["kept_file"], "b_labelled.png")
        self.assertNotIn("kept_drop_reason", duplicate)

    def test_output_stem_collision_across_extensions_and_case(self):
        high = self.source("high", priority=10)
        low = self.source("low", priority=0)
        Image.new("L", (24, 16)).save(self.annotation(high, "X.jpg"))
        Image.new("L", (24, 16), 255).save(self.annotation(low, "x.png"))

        with self.assertRaisesRegex(SystemExit, r"Output image stems collide.*\n  x"):
            self.assemble(low, high)
        self.assertFalse((self.root / "output").exists())

    def test_voc_labels_follow_the_annotation_name_not_filename(self):
        source = self.source("only", priority=0)
        Image.new("L", (24, 16), 0).save(self.annotation(source, "a.png", xmax=8))
        Image.new("L", (24, 16), 255).save(self.annotation(source, "b.png", xmax=20))
        # A copy-paste slip in a.xml names b's image.
        xml = Path(source["annotations"]) / "a.xml"
        xml.write_text(
            xml.read_text(encoding="utf-8").replace("<filename>a.png", "<filename>b.png"),
            encoding="utf-8",
        )

        report = self.assemble(source)
        self.assertEqual(report["images_total"], 2)
        self.assertEqual(report["dedup"]["removed"], 0)
        self.assertEqual(report["issues_by_kind"], {"filename_mismatch": 1})
        widths = {
            path.stem: float(path.read_text(encoding="utf-8").split()[3])
            for path in (self.root / "output" / "labels").rglob("*.txt")
        }
        # a.xml's box is 7 px wide and b.xml's 19 px, on 24 px wide images.
        self.assertAlmostEqual(widths["a"], 7 / 24, places=6)
        self.assertAlmostEqual(widths["b"], 19 / 24, places=6)

    def output_files(self):
        output = self.root / "output"
        return sorted(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file())

    def test_failed_overwrite_keeps_the_previous_output(self):
        high = self.source("high", priority=10)
        low = self.source("low", priority=0)
        Image.new("L", (24, 16)).save(self.annotation(high, "a.png"))
        self.assemble(high)
        before = self.output_files()
        Image.new("L", (24, 16), 255).save(self.annotation(low, "A.jpg"))

        with self.assertRaisesRegex(SystemExit, "Output image stems collide"):
            self.assemble(low, high, overwrite=True)
        self.assertEqual(self.output_files(), before)
        self.assertEqual([path.name for path in self.root.glob(".output*")], [])

    def test_overwrite_replaces_the_previous_output(self):
        source = self.source("only", priority=0)
        Image.new("L", (24, 16)).save(self.annotation(source, "a.png"))
        self.assemble(source)
        (Path(source["images"]) / "a.png").unlink()
        Image.new("L", (24, 16), 255).save(self.annotation(source, "b.png"))
        (Path(source["annotations"]) / "a.xml").unlink()

        self.assemble(source, overwrite=True)
        self.assertEqual({Path(name).name for name in self.output_files()}, {"b.png", "b.txt"})
        self.assertEqual([path.name for path in self.root.glob(".output*")], [])

    def test_overwrite_refuses_a_directory_it_did_not_generate(self):
        source = self.source("only", priority=0)
        Image.new("L", (24, 16)).save(self.annotation(source, "a.png"))
        archive = self.root / "output" / "VOC2028.zip"
        archive.parent.mkdir()
        archive.write_bytes(b"raw data")

        with self.assertRaisesRegex(SystemExit, r"Refusing to overwrite .*VOC2028\.zip"):
            self.assemble(source, overwrite=True)
        self.assertEqual(archive.read_bytes(), b"raw data")

    @staticmethod
    def jpeg(size, progressive=False):
        buffer = io.BytesIO()
        Image.new("RGB", size).save(buffer, format="JPEG", progressive=progressive)
        return buffer.getvalue()

    def test_jpeg_repair_appends_a_main_eoi_after_exif_thumbnail(self):
        thumbnail = self.jpeg((4, 4))
        tiff = (
            b"II" + struct.pack("<HI", 42, 8)
            + struct.pack("<HI", 0, 14)
            + struct.pack("<H", 2)
            + struct.pack("<HHII", 0x0201, 4, 1, 44)
            + struct.pack("<HHII", 0x0202, 4, 1, len(thumbnail))
            + struct.pack("<I", 0)
        )
        exif = b"Exif\x00\x00" + tiff + thumbnail
        app1 = b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif
        source = self.source("photos", priority=10)
        original = self.annotation(source, "thumb.jpg")
        main = self.jpeg((24, 16))
        without_eoi = main[:2] + app1 + main[2:-2] + b"padding"
        original.write_bytes(without_eoi)

        self.assertEqual(prepare_dataset.verify_jpeg(original)[3], ["no EOI marker"])
        report = self.assemble(source)
        destination, = (self.root / "output").glob("images/*/thumb.jpg")
        self.assertEqual(report["link_modes"], {"repaired copy": 1})
        self.assertEqual(destination.read_bytes(), without_eoi + b"\xff\xd9")
        with Image.open(destination) as decoded:
            decoded.load()
            self.assertEqual(decoded.size, (24, 16))
        self.assertEqual(original.read_bytes(), without_eoi)

    def test_jpeg_repair_discards_trailing_markers_after_the_main_eoi(self):
        source = self.root / "original.jpg"
        destination = self.root / "repaired.jpg"
        main = self.jpeg((24, 16), progressive=True)
        source.write_bytes(main + b"padding\xff\xd9more padding")

        self.assertEqual(prepare_dataset.repair_jpeg_tail(source, destination), "repaired copy")
        self.assertEqual(destination.read_bytes(), main)

    def test_jpeg_repair_rejects_an_undecodable_copy(self):
        source = self.root / "original.jpg"
        destination = self.root / "repaired.jpg"
        main = self.jpeg((24, 16))
        # Recode SOF0 as a comment while leaving the marker lengths intact.
        source.write_bytes(main.replace(b"\xff\xc0", b"\xff\xfe", 1))

        with self.assertRaises(OSError):
            prepare_dataset.repair_jpeg_tail(source, destination)
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
