"""Tests for multiview ranking and artifacts; no model download or GPU needed."""
import argparse
import csv
import importlib.util
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "clip_nearest_neighbors.py"
SPEC = importlib.util.spec_from_file_location("clip_nearest_neighbors", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class RankingTests(unittest.TestCase):
    def test_identical_objects_and_self_exclusion(self):
        features = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]], [[-1, 0], [0, -1]]], dtype=np.float32)
        _, _, pooled, matched = analysis.calculate_distances(features)
        neighbors = analysis.rank_neighbors(pooled, 2)
        self.assertEqual(neighbors[0, 0], 1)
        self.assertEqual(neighbors[1, 0], 0)
        self.assertAlmostEqual(float(pooled[0, 1]), 0, places=6)
        self.assertAlmostEqual(float(matched[0, 1]), 0, places=6)
        for i, row in enumerate(neighbors):
            self.assertNotIn(i, row)
        np.testing.assert_allclose(pooled, pooled.T)
        self.assertEqual(len(analysis.rank_pairs(pooled)), 3)

    def test_matching_views_retain_camera_information(self):
        values = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]], dtype=np.float32)
        _, _, pooled, matched = analysis.calculate_distances(values)
        self.assertAlmostEqual(float(pooled[0, 1]), 0, places=6)
        self.assertAlmostEqual(float(matched[0, 1]), 1, places=6)

    def test_invalid_embeddings(self):
        for value in [0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                analysis.calculate_distances(np.full((2, 2, 3), value))

    def test_hundred_object_counts(self):
        features = np.random.RandomState(0).normal(size=(100, 12, 32)).astype(np.float32)
        _, embeddings, pooled, matched = analysis.calculate_distances(features)
        self.assertEqual(embeddings.shape, (100, 32))
        self.assertEqual(pooled.shape, (100, 100))
        np.testing.assert_allclose(pooled, pooled.T, atol=1e-6)
        np.testing.assert_allclose(matched, matched.T, atol=1e-6)
        self.assertEqual(analysis.rank_neighbors(pooled, 5).size, 500)
        self.assertEqual(len(analysis.rank_pairs(pooled)), 4950)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "render_images").mkdir()

    def make_images(self, reverse=False):
        names = [(rank, sample, camera) for rank, sample in [(0, 0), (0, 1), (1, 0)] for camera in [0, 30]]
        for rank, sample, camera in reversed(names) if reverse else names:
            path = self.root / "render_images" / f"rank_{rank:02d}_render_{sample:06d}_cam_{camera:02d}.png"
            Image.new("RGB", (32, 32), (rank * 80, sample * 80, camera)).save(str(path))

    def test_discovery_order_and_rank_identity(self):
        self.make_images(reverse=True)
        ids, cameras, _, manifest = analysis.discover_images(self.root, 30)
        self.assertEqual(ids, ["rank_00_sample_000000", "rank_00_sample_000001", "rank_01_sample_000000"])
        self.assertEqual(cameras, [0, 30])
        self.assertEqual(len(manifest), 6)
        first = analysis.discover_images(self.root, 30)
        for path in (self.root / "render_images").iterdir():
            path.unlink()
        self.make_images(reverse=False)
        second = analysis.discover_images(self.root, 30)
        self.assertEqual(first, second)

    def test_missing_and_corrupt_views(self):
        self.make_images()
        path = self.root / "render_images" / "rank_00_render_000000_cam_30.png"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing camera IDs"):
            analysis.discover_images(self.root, 30)
        path.write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "Cannot read image"):
            analysis.discover_images(self.root, 30)

    def test_existing_output_is_preserved(self):
        output = self.root / "existing"
        output.mkdir()
        sentinel = output / "summary.json"
        sentinel.write_text("preserve me")
        argv = [str(SCRIPT), "--input-dir", str(self.root), "--output-dir", str(output)]
        with mock.patch("sys.argv", argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            analysis.main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(sentinel.read_text(), "preserve me")

    def test_artifacts_and_report_references(self):
        self.make_images()
        ids, cameras, paths, manifest = analysis.discover_images(self.root, 30)
        features = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]], [[-1, 0], [0, -1]]], dtype=np.float32)
        destination = self.root / "results"
        destination.mkdir()
        args = argparse.Namespace(top_k=2, top_pairs=2, input_dir=self.root, batch_size=16)
        summary = analysis.save_results(destination, ids, cameras, paths, manifest, features,
                                        {"model": "synthetic-test"}, args)
        self.assertEqual(summary["unique_pair_count"], 3)
        with (destination / "nearest_neighbors.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["object_id"], ids[0])
        self.assertEqual(rows[0]["neighbor_id"], ids[1])
        report = (destination / "report.html").read_text()
        import re
        for reference in re.findall(r'(?:src|href)="([^"]+)"', report):
            self.assertTrue((destination / reference).is_file(), reference)
        self.assertIn(f"<th>{ids[0]}</th>", report)
        self.assertEqual(json.loads((destination / "object_ids.json").read_text()), ids)
        with np.load(str(destination / "embeddings.npz")) as values:
            self.assertEqual(values["view_embeddings"].shape, (3, 2, 2))


if __name__ == "__main__":
    unittest.main()
