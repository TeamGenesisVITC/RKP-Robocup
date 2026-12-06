"""Application wiring: pipeline + HTTP server."""

from __future__ import annotations

import time

from .config import Config
from .pipeline import Pipeline
from .webui import WebServer


class PersonFollowApp:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pipeline = Pipeline(cfg)
        self.server: WebServer | None = None

    def start(self) -> None:
        self.pipeline.start()
        try:
            self.server = WebServer(self.pipeline, self.cfg.host, self.cfg.port)
            self.server.start()
        except Exception:
            self.pipeline.stop()
            raise

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
        self.pipeline.stop()

    def wait(self, interval: float = 0.5) -> None:
        while True:
            time.sleep(interval)

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.cfg.host in ("0.0.0.0", "::") else self.cfg.host
        return f"http://{host}:{self.cfg.port}/"
