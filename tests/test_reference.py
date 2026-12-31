"""Check source calibration, scene groups and configuration paths."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from csrpv.cli import Settings
from csrpv.g2 import (
    GRID,
    REFERENCE,
    load_calibration,
    reference_calibration,
    select_threshold,
)
from csrpv.splits import ROLES, SPLITS
from csrpv.utils import write_json


class CalibrationTests(unittest.TestCase):
    def test_original_source_decision(self):
        result = reference_calibration()
        self.assertEqual(result["threshold"], 0.74)

    def test_modified_threshold_rejected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            counts = (REFERENCE / "source_counts.csv").read_text(encoding="utf-8")
            (folder / "source_counts.csv").write_bytes(counts.encode())
            result = reference_calibration()
            write_json(folder / "frozen.json", result)
            self.assertEqual(load_calibration(folder), result)
            result["threshold"] -= 0.01
            write_json(folder / "frozen.json", result)
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_calibration(folder)

    def test_g2_moves_with_the_data(self):
        rows = []
        for region in ("east", "west"):
            for i, tau in enumerate(GRID, start=1):
                tp = 100 - max(i - 37, 0)
                rows.append(
                    dict(
                        region=region,
                        threshold=tau,
                        tp=tp,
                        fn=100 - tp,
                        fp=max(37 - i, 0),
                        background_fp=0,
                        augmented_fp=0,
                        negative_pixels=200,
                    )
                )
        self.assertEqual(select_threshold(rows), 0.37)
        with self.assertRaisesRegex(ValueError, "threshold"):
            select_threshold(rows[:-1])

    def test_fallback_when_peaks_do_not_overlap(self):
        rows = []
        for region in ("east", "west"):
            for i, tau in enumerate(GRID, start=1):
                tp = 100 - i
                rows.append(
                    dict(
                        region=region,
                        threshold=tau,
                        tp=tp,
                        fn=100 - tp,
                        fp=0,
                        background_fp=200 if i < 20 else 0,
                        augmented_fp=0,
                        negative_pixels=400,
                    )
                )
        self.assertEqual(select_threshold(rows), 0.01)


class SettingsTests(unittest.TestCase):
    def test_empty_paths_never_resolve_to_working_directory(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "settings.json"
            path.write_text('{"output":"run", "scene_images":""}', encoding="utf-8")
            cfg = Settings(path)
            self.assertEqual(cfg.output, path.parent.resolve() / "run")
            with self.assertRaisesRegex(ValueError, "scene_images"):
                cfg.path("scene_images")

    def test_scene_assignment(self):
        self.assertEqual(SPLITS["development"], ("A", "B", "C"))
        self.assertEqual(SPLITS["frozen"], ("D",))
        self.assertEqual(SPLITS["all"], tuple("ABCD"))
        self.assertEqual([ROLES[s] for s in "ABC"], ["Development and diagnostics"] * 3)
        self.assertEqual(ROLES["D"], "Frozen evaluation")
