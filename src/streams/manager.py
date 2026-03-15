"""
Manages up to 15+ concurrent video streams using a thread pool.
Each stream runs independently and pushes annotated frames + detections
into a shared results dict.
"""
import cv2
import threading
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from src.detector.ensemble import EnsembleDetector


class StreamManager:
    def __init__(self, max_streams: int = 16):
        self._detector = EnsembleDetector()
        self._executor = ThreadPoolExecutor(max_workers=max_streams)
        self._streams: dict[str, dict] = {}   # stream_id -> metadata
        self._results: dict[str, dict] = {}   # stream_id -> latest result
        self._stop_flags: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def add_stream(self, stream_id: str, source: int | str):
        if stream_id in self._streams:
            return
        stop = threading.Event()
        self._stop_flags[stream_id] = stop
        self._streams[stream_id] = {"source": source, "fps": 0.0, "frame_count": 0}
        self._executor.submit(self._run, stream_id, source, stop)

    def remove_stream(self, stream_id: str):
        if stream_id in self._stop_flags:
            self._stop_flags[stream_id].set()
            self._streams.pop(stream_id, None)
            self._results.pop(stream_id, None)

    def get_result(self, stream_id: str) -> dict | None:
        return self._results.get(stream_id)

    def list_streams(self) -> list[dict]:
        with self._lock:
            return [
                {"stream_id": sid, **meta}
                for sid, meta in self._streams.items()
            ]

    def _run(self, stream_id: str, source, stop: threading.Event):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return
        prev = time.time()
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            dets = self._detector.predict(frame, stream_id=stream_id)
            annotated = self._annotate(frame, dets)
            now = time.time()
            fps = round(1.0 / max(now - prev, 1e-6), 1)
            prev = now
            with self._lock:
                if stream_id in self._streams:
                    self._streams[stream_id]["fps"] = fps
                    self._streams[stream_id]["frame_count"] += 1
                self._results[stream_id] = {
                    "detections": dets,
                    "fps": fps,
                    "frame": annotated,
                }
        cap.release()

    @staticmethod
    def _annotate(frame: np.ndarray, dets: list[dict]) -> np.ndarray:
        for d in dets:
            x1, y1, x2, y2 = map(int, d["bbox"])
            label = f"{d['label']} {d['confidence']:.2f} (x{d['votes']})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)
        return frame

    def shutdown(self):
        for flag in self._stop_flags.values():
            flag.set()
        self._executor.shutdown(wait=False)
