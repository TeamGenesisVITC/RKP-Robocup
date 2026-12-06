"""Process-tree RSS monitor for the tracker + LiDAR bridge + fusion.

The three source processes are found by the TCP ports they listen on.  Sampling
is cached for one second so the 10 Hz dashboard poll does not hammer psutil.
"""

from __future__ import annotations

import os
import threading
import time

try:
    import psutil
except Exception:  # pragma: no cover - requirements install psutil
    psutil = None


class ResourceMonitor:
    def __init__(self, tracker_port: int = 8099, bridge_port: int = 8098,
                 interval_s: float = 1.0, fusion_limit_mb: float = 200.0,
                 stack_limit_mb: float = 4096.0, fusion_pid: int | None = None):
        self.tracker_port = int(tracker_port)
        self.bridge_port = int(bridge_port)
        self.interval_s = max(0.25, float(interval_s))
        self.fusion_limit_mb = float(fusion_limit_mb)
        self.stack_limit_mb = float(stack_limit_mb)
        self.fusion_pid = int(fusion_pid or os.getpid())
        self._lock = threading.Lock()
        self._last_t = 0.0
        self._data = self._empty()

    def set_ports(self, tracker_port: int | None, bridge_port: int | None) -> None:
        with self._lock:
            if tracker_port:
                self.tracker_port = int(tracker_port)
            if bridge_port:
                self.bridge_port = int(bridge_port)
            self._last_t = 0.0

    def _empty(self) -> dict:
        return {
            "ok": False,
            "fusion_rss_mb": None,
            "tracker_rss_mb": None,
            "bridge_rss_mb": None,
            "stack_rss_mb": None,
            "fusion_limit_mb": self.fusion_limit_mb,
            "stack_limit_mb": self.stack_limit_mb,
            "fusion_under_limit": None,
            "stack_under_limit": None,
            "roots": {"fusion": self.fusion_pid, "tracker": None, "bridge": None},
            "processes": [],
            "sampled_at": None,
            "error": None,
        }

    def _pid_for_port(self, port: int) -> int | None:
        if psutil is None:
            return None
        try:
            conns = psutil.net_connections(kind="inet")
        except Exception:
            return None
        for c in conns:
            try:
                if (c.status == psutil.CONN_LISTEN and c.laddr is not None
                        and int(c.laddr.port) == int(port) and c.pid):
                    return int(c.pid)
            except Exception:
                continue
        return None

    def _tree(self, pid: int | None) -> tuple[float | None, list[dict]]:
        if psutil is None or not pid:
            return None, []
        try:
            root = psutil.Process(pid)
        except Exception:
            return None, []
        procs: list[dict] = []
        seen: set[int] = set()
        total = 0
        try:
            tree = [root] + root.children(recursive=True)
        except Exception:
            tree = [root]
        for p in tree:
            try:
                if p.pid in seen:
                    continue
                seen.add(p.pid)
                rss = p.memory_info().rss
                total += int(rss)
                procs.append({
                    "pid": int(p.pid),
                    "name": p.name(),
                    "rss_mb": round(rss / (1024.0 * 1024.0), 1),
                })
            except Exception:
                continue
        if not procs:
            return None, []
        return total / (1024.0 * 1024.0), procs

    def _sample(self) -> dict:
        if psutil is None:
            data = self._empty()
            data["error"] = "psutil not installed"
            data["sampled_at"] = round(time.time(), 3)
            return data

        tracker_pid = self._pid_for_port(self.tracker_port)
        bridge_pid = self._pid_for_port(self.bridge_port)
        fusion_mb, fusion_procs = self._tree(self.fusion_pid)
        tracker_mb, tracker_procs = self._tree(tracker_pid)
        bridge_mb, bridge_procs = self._tree(bridge_pid)

        # Sum unique process trees; the fusion process is always present.
        by_pid: dict[int, float] = {}
        for group in (fusion_procs, tracker_procs, bridge_procs):
            for p in group:
                by_pid[p["pid"]] = p["rss_mb"]
        stack_mb = round(sum(by_pid.values()), 1) if by_pid else None

        data = {
            "ok": True,
            "fusion_rss_mb": None if fusion_mb is None else round(fusion_mb, 1),
            "tracker_rss_mb": None if tracker_mb is None else round(tracker_mb, 1),
            "bridge_rss_mb": None if bridge_mb is None else round(bridge_mb, 1),
            "stack_rss_mb": stack_mb,
            "fusion_limit_mb": self.fusion_limit_mb,
            "stack_limit_mb": self.stack_limit_mb,
            "fusion_under_limit": (None if fusion_mb is None
                                   else fusion_mb <= self.fusion_limit_mb),
            "stack_under_limit": (None if stack_mb is None
                                  else stack_mb <= self.stack_limit_mb),
            "roots": {"fusion": self.fusion_pid, "tracker": tracker_pid,
                      "bridge": bridge_pid},
            "processes": fusion_procs + tracker_procs + bridge_procs,
            "sampled_at": round(time.time(), 3),
            "error": None,
        }
        return data

    def snapshot(self, force: bool = False) -> dict:
        now = time.monotonic()
        with self._lock:
            if force or (now - self._last_t) >= self.interval_s:
                self._data = self._sample()
                self._last_t = now
            return dict(self._data)


__all__ = ["ResourceMonitor"]
