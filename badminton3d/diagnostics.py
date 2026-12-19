"""Local camera and hit diagnostics, sharing the perf_counter clock."""
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import mkdtemp
from threading import Event, Lock, Thread
from time import perf_counter

import cv2
import numpy as np


def _json_value(value):
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class DiagnosticRecording:
    def __init__(self, root, settings):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc)
        self.path = Path(mkdtemp(prefix=stamp.strftime("%Y%m%d-%H%M%S-"), dir=root))
        (self.path / "camera").mkdir()
        log = (self.path / "events.jsonl").open("w", encoding="utf-8", buffering=1)
        self.error = None
        self._queue = Queue(maxsize=96)
        self._lock = Lock()
        self._stopping = Event()
        self._dropped = {"camera": 0, "game": 0}
        self.record("start", {"schema": 1, "utc": stamp.isoformat(), "settings": settings})
        self._thread = Thread(target=self._write, args=(log,), name="hit-diagnostics", daemon=True)
        self._thread.start()

    def record(self, kind, data, bgr=None):
        with self._lock:
            if self._stopping.is_set():
                return
            try:
                self._queue.put_nowait((kind, perf_counter(), data, bgr))
            except Full:
                self._dropped[kind] += 1

    def close(self):
        with self._lock:
            self._stopping.set()
        self._thread.join()

    def _write(self, log):
        try:
            with log:
                while not self._stopping.is_set() or not self._queue.empty():
                    try:
                        kind, timestamp, data, bgr = self._queue.get(timeout=0.1)
                    except Empty:
                        continue
                    image = None
                    if bgr is not None:
                        ok, image = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
                        if not ok:
                            raise OSError("摄像头帧编码失败")
                        data["image"] = f"camera/{data['seq']:08d}.jpg"
                    line = json.dumps(_json_value({"type": kind, "t": timestamp, **data}),
                                      ensure_ascii=False, allow_nan=False) + "\n"
                    if image is not None:
                        (self.path / data["image"]).write_bytes(image.tobytes())
                    log.write(line)
                log.write(json.dumps({"type": "stop", "t": perf_counter(), "dropped": self._dropped}) + "\n")
        except (OSError, ValueError, TypeError, cv2.error) as exc:
            self.error = str(exc)
        finally:
            with self._lock:
                self._stopping.set()
                while not self._queue.empty():
                    self._queue.get_nowait()
