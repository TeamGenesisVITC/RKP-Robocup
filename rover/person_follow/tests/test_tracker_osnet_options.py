"""Tracker-option validation and OSNet-AIN checkpoint fallback tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import yaml

try:
    from _helpers import ROOT  # noqa: F401 - inserts project root into sys.path
except ImportError:  # ``python -m unittest tests.test_tracker_osnet_options``
    from tests._helpers import ROOT  # noqa: F401

from person_follow import reid
from person_follow.config import Config
from person_follow.options import OSNET_FALLBACK_MODEL, TRACKER_CHOICES
from person_follow.tracker import tracker_config_path


class TrackerOptionTests(unittest.TestCase):
    def test_default_tracker_is_botsort(self):
        self.assertEqual(Config().tracker, "botsort")

    def test_every_tracker_choice_has_a_bundled_config(self):
        for name in TRACKER_CHOICES:
            with self.subTest(tracker=name):
                path = tracker_config_path(name)
                self.assertTrue(os.path.isfile(path), path)
                with open(path, encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
                self.assertEqual(data["tracker_type"], name)

    def test_botsort_uses_the_recommended_parameters(self):
        with open(tracker_config_path("botsort"), encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        self.assertEqual(data["track_high_thresh"], 0.5)
        self.assertEqual(data["track_low_thresh"], 0.1)
        self.assertEqual(data["new_track_thresh"], 0.6)
        self.assertEqual(data["track_buffer"], 45)
        self.assertEqual(data["gmc_method"], "sparseOptFlow")

    def test_unknown_tracker_is_rejected(self):
        for bad in ("deepsort", "", "BoT-SORT"):
            with self.subTest(tracker=bad):
                with self.assertRaises(ValueError):
                    Config(tracker=bad).validate()
                with self.assertRaises(ValueError):
                    tracker_config_path(bad)

    def test_unknown_osnet_model_is_rejected(self):
        with self.assertRaises(ValueError):
            Config(osnet_model="osnet_ain_x9_9").validate()

    def test_known_choices_validate(self):
        for name in TRACKER_CHOICES:
            Config(tracker=name).validate()
        Config(osnet_model="osnet_ain_x1_0").validate()


class OSNetFallbackTests(unittest.TestCase):
    def _fake_factory(self, calls: list[tuple[str, str, str]], fail_models=()):
        def factory(model_name, model_path, device):
            calls.append((model_name, model_path, device))
            if model_name in fail_models:
                raise RuntimeError(f"unsupported architecture {model_name}")
            return object()

        return factory

    def test_missing_ain_checkpoint_falls_back_to_x025(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, str, str]] = []
            with mock.patch.object(reid, "_feature_extractor",
                                   self._fake_factory(calls)):
                embedder = reid.OSNetEmbedder("osnet_ain_x1_0", device="cpu",
                                              checkpoint_dir=tmp)
        self.assertEqual(embedder.requested_model, "osnet_ain_x1_0")
        self.assertEqual(embedder.model_name, OSNET_FALLBACK_MODEL)
        self.assertEqual(calls[0][0], OSNET_FALLBACK_MODEL)
        self.assertEqual(calls[0][1], "")  # no checkpoint -> ImageNet features
        self.assertFalse(embedder.reid_weights)
        self.assertIn("not found", embedder.fallback_note)
        self.assertIn("osnet_ain_x1_0", embedder.detail)

    def test_existing_ain_checkpoint_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "osnet_ain_x1_0_msmt17.pth")
            with open(path, "wb") as fh:
                fh.write(b"not-a-real-checkpoint")
            calls: list[tuple[str, str, str]] = []
            with mock.patch.object(reid, "_feature_extractor",
                                   self._fake_factory(calls)):
                embedder = reid.OSNetEmbedder("osnet_ain_x1_0", device="cpu",
                                              checkpoint_dir=tmp)
        self.assertEqual(embedder.model_name, "osnet_ain_x1_0")
        self.assertTrue(embedder.reid_weights)
        self.assertEqual(calls, [("osnet_ain_x1_0", path, "cpu")])
        self.assertEqual(embedder.fallback_note, "")

    def test_architecture_load_failure_falls_back_to_x025(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("osnet_ain_x1_0_msmt17.pth",
                         "osnet_x0_25_msmt17.pth"):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(b"not-a-real-checkpoint")
            calls: list[tuple[str, str, str]] = []
            with mock.patch.object(
                    reid, "_feature_extractor",
                    self._fake_factory(calls, fail_models=("osnet_ain_x1_0",))):
                embedder = reid.OSNetEmbedder("osnet_ain_x1_0", device="cpu",
                                              checkpoint_dir=tmp)
        self.assertEqual([c[0] for c in calls],
                         ["osnet_ain_x1_0", OSNET_FALLBACK_MODEL])
        self.assertEqual(embedder.model_name, OSNET_FALLBACK_MODEL)
        self.assertTrue(embedder.reid_weights)
        self.assertIn("failed to load", embedder.fallback_note)

    def test_explicit_missing_model_path_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, str, str]] = []
            with mock.patch.object(reid, "_feature_extractor",
                                   self._fake_factory(calls)):
                embedder = reid.OSNetEmbedder(
                    "osnet_ain_x1_0", device="cpu",
                    model_path=os.path.join(tmp, "missing.pth"),
                    checkpoint_dir=tmp)
        self.assertEqual(embedder.model_name, OSNET_FALLBACK_MODEL)
        self.assertIn("checkpoint not found", embedder.fallback_note)


if __name__ == "__main__":
    unittest.main()
