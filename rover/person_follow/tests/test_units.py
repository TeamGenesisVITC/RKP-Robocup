"""Unit tests: IoU tracker, histogram/click logic and deterministic re-ID."""

from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

try:
    from _helpers import ROOT, wait_until  # noqa: F401 - inserts project root into sys.path
except ImportError:  # ``python -m unittest tests.test_units``
    from tests._helpers import ROOT, wait_until  # noqa: F401

from person_follow.config import Config
from person_follow.detector import ultralytics_installed
from person_follow.pipeline import Pipeline
from person_follow.reid import (AppearanceEngine, TargetManager, TorsoHistory,
                                hist_similarity, hsv_hist, select_track_at, torso_crop)
from person_follow.sources import (SyntheticSource, VideoFileSource, render_scene)
from person_follow.tracker import IoUTracker, Track
from person_follow.types import Detection


def make_track(track_id: int, box: tuple[float, float, float, float],
               now: float = 100.0, confirmed: bool = True) -> Track:
    return Track(track_id=track_id, bbox=Detection(*box), score=1.0,
                 confirmed=confirmed, last_update=now)


class TrackerTests(unittest.TestCase):
    def test_ids_stable_and_track_expires(self):
        tracker = IoUTracker(iou_threshold=0.3, max_age_s=1.0, min_hits=2)
        box = Detection(10, 10, 60, 120)
        seen = []
        for i in range(5):
            tracks = tracker.update([Detection(*box.as_list())], now=i * 0.1)
            seen.extend(t.track_id for t in tracks if t.confirmed)
        self.assertEqual(len(set(seen)), 1, "stable ID expected while detections continue")
        self.assertTrue(all(t.confirmed for t in tracker.tracks))

        # No detections for longer than max_age -> track is gone.
        tracker.update([], now=1.0)
        remaining = tracker.update([], now=2.5)
        self.assertEqual(remaining, [])

        # A reappearing person gets a new ID.
        tracks = tracker.update([Detection(*box.as_list())], now=2.6)
        new_ids = [t.track_id for t in tracks]
        self.assertNotIn(seen[0], new_ids)

    def test_click_prefers_smaller_containing_box(self):
        big = make_track(1, (0, 0, 200, 300))
        small = make_track(2, (50, 50, 100, 150))
        picked = select_track_at([big, small], 60, 60, max_dist=10)
        self.assertIsNotNone(picked)
        self.assertEqual(picked.track_id, 2)

    def test_click_far_away_returns_none(self):
        track = make_track(1, (100, 100, 200, 300))
        self.assertIsNone(select_track_at([track], 5, 5, max_dist=20))

    def test_stale_track_not_clickable(self):
        track = make_track(1, (100, 100, 200, 300))
        track.time_since_update = 1
        self.assertIsNone(select_track_at([track], 150, 150))


class DescriptorTests(unittest.TestCase):
    def test_torso_histogram_separates_colours(self):
        blue = np.full((100, 60, 3), (200, 80, 45), dtype=np.uint8)
        blue2 = np.full((100, 60, 3), (180, 90, 60), dtype=np.uint8)  # lighting shift
        red = np.full((100, 60, 3), (40, 45, 205), dtype=np.uint8)
        hb, hb2, hr = hsv_hist(blue), hsv_hist(blue2), hsv_hist(red)
        self.assertGreater(hist_similarity(hb, hb2), 0.65)
        self.assertLess(hist_similarity(hb, hr), 0.05)

    def test_torso_crop_shape_and_min_height(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        bbox = Detection(100, 50, 180, 300)
        crop = torso_crop(frame, bbox, min_height=48)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.ndim, 3)
        self.assertGreater(crop.shape[0], 16)
        self.assertIsNone(torso_crop(frame, Detection(100, 50, 180, 70), min_height=48))


class DeterministicReIdTests(unittest.TestCase):
    """Run the synthetic scene on a fake clock (no sleeps, no camera)."""

    def test_target_survives_id_loss_and_distractor(self):
        cfg = Config(source_kind="test", test_cycle_s=12.0, max_proc_fps=30,
                     similarity_threshold=0.55)
        engine = AppearanceEngine()
        history = TorsoHistory()
        tracker = IoUTracker(cfg.track_iou, cfg.track_max_age_s, cfg.track_min_hits)
        target = TargetManager(cfg, engine, history)
        width, height = 640, 360
        dt = 1.0 / 15.0

        enrolled = False
        old_id = None
        lost_at = None
        locked_other_person = False
        final = None
        tf = 0.0
        steps = int(10.0 / dt) + 1
        for i in range(steps):
            t = i * dt
            tf = t
            frame, dets = render_scene(width, height, t, cfg.test_cycle_s)
            tracks = tracker.update(dets, t, width, height)
            history.update(tracks, frame, t, cfg.reid_min_box_height)
            target.update(frame, tracks, t)

            if not enrolled and t >= 1.0:
                candidate = next((tr for tr in tracks
                                  if tr.label == "person:A" and tr.confirmed
                                  and tr.time_since_update == 0), None)
                if candidate is not None:
                    result = target.enroll(frame, tracks, t, click=candidate.center)
                    self.assertTrue(result["ok"], result)
                    old_id = result["track_id"]
                    enrolled = True

            if enrolled:
                snap = target.snapshot(t)
                if snap["state"] == "lost" and lost_at is None:
                    lost_at = t
                if (snap["state"] == "acquired" and snap["track_id"] is not None
                        and snap["track_id"] != old_id):
                    target_track = next(tr for tr in tracks if tr.track_id == snap["track_id"])
                    if target_track.label != "person:A":
                        locked_other_person = True
                final = snap

        self.assertTrue(enrolled, "target never enrolled")
        self.assertIsNotNone(lost_at, "target never entered LOST state")
        self.assertGreater(lost_at, 5.0)
        self.assertLess(lost_at, 7.0)
        self.assertFalse(locked_other_person, "re-ID locked onto the red distractor")
        self.assertEqual(final["state"], "acquired")
        self.assertNotEqual(final["track_id"], old_id,
                            "expected a new tracker ID after the occlusion gap")
        self.assertGreaterEqual(final["reid_count"], 1)
        self.assertGreater(final["last_similarity"], 0.80)

        # Explicitly verify the distractor alone does not satisfy re-ID while
        # the blue target is hidden: at t=6.5 only person B is on screen.
        frame, dets = render_scene(width, height, 6.5, cfg.test_cycle_s)
        self.assertTrue(all(d.label == "person:B" for d in dets))


class SourceTests(unittest.TestCase):
    def _make_video(self) -> str:
        fd, path = tempfile.mkstemp(suffix=".avi")
        os.close(fd)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        self.assertTrue(writer.isOpened(), "MJPG VideoWriter unavailable")
        for i in range(6):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:] = (i * 20, 40, 100)
            writer.write(frame)
        writer.release()
        return path

    def test_video_file_loops_or_stops(self):
        path = self._make_video()
        try:
            no_loop = VideoFileSource(path, loop=False)
            frames = [no_loop.read() for _ in range(12)]
            valid = [f for f in frames if f is not None]
            self.assertEqual(len(valid), 6)
            self.assertTrue(all(f.shape[:2] == (48, 64) for f in valid))
            self.assertIsNone(no_loop.read())
            self.assertIn("end of video", no_loop.status()["last_error"] or "")
            no_loop.close()

            looping = VideoFileSource(path, loop=True)
            valid = [f for f in (looping.read() for _ in range(14)) if f is not None]
            self.assertGreaterEqual(len(valid), 12, "looping source should keep reading")
            looping.close()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def test_synthetic_source_boxes_contain_the_people(self):
        source = SyntheticSource(640, cycle_s=12)
        frame = source.read()
        dets = source.ground_truth()
        self.assertEqual(frame.shape[:2], (360, 640))
        self.assertTrue(any(d.label == "person:A" for d in dets))
        self.assertTrue(any(d.label == "person:B" for d in dets))
        for det in dets:
            self.assertGreaterEqual(det.x1, 0)
            self.assertLessEqual(det.x2, 640)
            self.assertGreater(det.width, 30)
            self.assertGreater(det.height, 80)
        a = next(d for d in dets if d.label == "person:A")
        crop = frame[int(a.y1):int(a.y2), int(a.x1):int(a.x2)]
        # BGR blue torso must actually be inside the reported box.
        blue = ((crop[:, :, 0] > 150) & (crop[:, :, 1] < 130) & (crop[:, :, 2] < 100))
        self.assertGreater(float(blue.mean()), 0.05)
        source.close()


class BackendFallbackTests(unittest.TestCase):
    @unittest.skipIf(ultralytics_installed(), "ultralytics is installed")
    def test_missing_yolo_falls_back_to_hog(self):
        cfg = Config(source_kind="test", detector="yolo", proc_width=320,
                     max_proc_fps=10)
        pipeline = Pipeline(cfg)
        pipeline.start()
        try:
            status = wait_until(
                lambda: (lambda s: s if s["pipeline"]["detector"].get("backend") == "hog"
                         else None)(pipeline.status()),
                timeout=6, message="HOG fallback after missing YOLO")
        finally:
            pipeline.stop()
        self.assertFalse(pipeline.alive)
        reason = status["pipeline"]["detector"].get("reason", "").lower()
        self.assertIn("yolo", reason)
        self.assertTrue(status["pipeline"]["detector"]["native_tracking"] is False)


if __name__ == "__main__":
    unittest.main()
