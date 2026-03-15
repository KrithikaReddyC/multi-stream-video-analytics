"""
Alert engine — fires when a detection exceeds confidence threshold
or when object count in a stream exceeds a limit.
Keeps an in-memory alert log (swap for DB/webhook in production).
"""
import time
from dataclasses import dataclass, field


@dataclass
class Alert:
    stream_id: str
    label: str
    confidence: float
    reason: str
    timestamp: float = field(default_factory=time.time)


class AlertEngine:
    def __init__(self, conf_threshold: float = 0.85, max_objects: int = 10):
        self.conf_threshold = conf_threshold
        self.max_objects = max_objects
        self._log: list[Alert] = []

    def evaluate(self, stream_id: str, detections: list[dict]) -> list[Alert]:
        new_alerts = []

        for d in detections:
            if d["confidence"] >= self.conf_threshold:
                new_alerts.append(Alert(
                    stream_id=stream_id,
                    label=d["label"],
                    confidence=d["confidence"],
                    reason=f"High-confidence detection ({d['confidence']:.2f})",
                ))

        if len(detections) >= self.max_objects:
            new_alerts.append(Alert(
                stream_id=stream_id,
                label="crowd",
                confidence=1.0,
                reason=f"Object count {len(detections)} exceeded limit {self.max_objects}",
            ))

        self._log.extend(new_alerts)
        return new_alerts

    def get_recent(self, n: int = 50) -> list[dict]:
        return [
            {"stream_id": a.stream_id, "label": a.label,
             "confidence": a.confidence, "reason": a.reason,
             "timestamp": a.timestamp}
            for a in self._log[-n:]
        ]
