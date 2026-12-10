"""Log everything the arm reports, from the first motion on.

TrialLogger polls the arm at the control rate in a background thread and writes one JSON line per sample:
time, the reported joints, and the last target sent. Use it around every bring-up move; the logs are what the
actuator profile (configs/actuator_profiles.json) and the calibration are later fitted from.

    with Parol6Arm(real=True) as arm, TrialLogger(arm, "reversal_base"):
        arm.move_to(q)

Files go to runs/trials/<time>_<label>.jsonl. Radians (MJCF convention) and seconds.

UNTESTED: written without the arm and never executed (hard rule 1). Not known yet: whether the API's client
may be queried from a second thread while a blocking move is in progress. If it may not, poll from the main
thread between moves instead.
"""

from __future__ import annotations

import json
import threading
import time

from hardware.arm import ArmError, Parol6Arm
from hardware.joint_map import REPO

RATE_HZ = 20.0


class TrialLogger:
    def __init__(self, arm: Parol6Arm, label: str, rate_hz: float = RATE_HZ):
        self.arm, self.period = arm, 1.0 / rate_hz
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        self.path = REPO / "runs" / "trials" / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe}.jsonl"
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.missed = 0

    def note(self, text: str) -> None:
        """Write a marker line (for example 'pawn released'). Only inside the `with` block."""
        self._write({"t": time.time(), "note": text})

    def _write(self, row: dict) -> None:
        with self._lock:
            self._file.write(json.dumps(row) + "\n")
            self._file.flush()

    def _run(self) -> None:
        next_time = time.monotonic()
        while not self._stop.is_set():
            try:
                q = self.arm.read()
                target = self.arm.last_target
                self._write({"t": time.time(), "q": q.tolist(), "target": None if target is None else target.tolist()})
                self.samples += 1
            except ArmError:
                self.missed += 1
            next_time += self.period
            self._stop.wait(max(0.0, next_time - time.monotonic()))

    def __enter__(self) -> "TrialLogger":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._file.close()
        print(f"Logged {self.samples} samples ({self.missed} missed) to {self.path}")
