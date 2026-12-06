"""Small shared option sets (no heavy imports).

Keeping these here lets ``config``, ``run``, ``tracker`` and ``reid`` agree on
the accepted values without importing torch/ultralytics at module load time.
"""

from __future__ import annotations

# Ultralytics native trackers we expose.  Each has a bundled YAML so the
# association parameters do not silently change with an ultralytics upgrade.
TRACKER_CHOICES = ("botsort", "bytetrack", "tracktrack")
DEFAULT_TRACKER = "botsort"
TRACKER_LABELS = {
    "botsort": "BoT-SORT",
    "bytetrack": "ByteTrack",
    "tracktrack": "TrackTrack",
}

# torchreid model names with MSMT17 checkpoints in its model zoo.  The AIN
# x1.0 variant is the default; x0.25 remains the automatic fallback.
OSNET_MODELS = (
    "osnet_x0_25",
    "osnet_x0_5",
    "osnet_x1_0",
    "osnet_ain_x1_0",
    "osnet_ibn_x1_0",
)
DEFAULT_OSNET_MODEL = "osnet_ain_x1_0"
OSNET_FALLBACK_MODEL = "osnet_x0_25"
