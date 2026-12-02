"""Start and monitor the local Fasttrade markout study."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

PROJECT = Path(r"C:\Users\Daniel\volcast")
HELPER = PROJECT / "tools" / "run-kalshi-markout-from-saved-key.ps1"
REPORT = Path(r"C:\Users\Daniel\fasttrade\live\markout-report.json")
LOG = PROJECT / ".volcast" / "fasttrade-runner.log"


class ResearchRunner:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.started_at: float | None = None
        self.error: str | None = None

    def start(self) -> dict:
        if self.process and self.process.poll() is None:
            return self.status()
        if not HELPER.is_file():
            self.error = "The local Fasttrade setup file is missing."
            return self.status()
        LOG.parent.mkdir(parents=True, exist_ok=True)
        try:
            log = LOG.open("a", encoding="utf-8")
            self.process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HELPER)],
                cwd=PROJECT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.started_at = time.time()
            self.error = None
        except OSError as exc:
            self.error = f"Could not start the local study: {exc}"
        return self.status()

    def status(self) -> dict:
        running = bool(self.process and self.process.poll() is None)
        if not running and self.process is not None and self.process.returncode not in (None, 0):
            self.error = f"Fasttrade stopped with exit code {self.process.returncode}."
        return {
            "running": running,
            "report_ready": REPORT.is_file(),
            "started_at": self.started_at,
            "error": self.error,
            "log_path": str(LOG),
        }


runner = ResearchRunner()
