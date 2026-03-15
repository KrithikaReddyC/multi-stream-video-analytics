"""
FastAPI service:
  POST /streams/add          → register a new stream source
  DELETE /streams/{id}       → remove a stream
  GET  /streams              → list all active streams + FPS
  GET  /streams/{id}/stream  → MJPEG live feed for a stream
  GET  /streams/{id}/detections → latest detections for a stream
  GET  /alerts               → recent alert log
"""
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.streams.manager import StreamManager
from src.alerts.engine import AlertEngine

app = FastAPI(title="Multi-Stream Video Analytics", version="1.0.0")
manager = StreamManager(max_streams=16)
alert_engine = AlertEngine()


class StreamRequest(BaseModel):
    stream_id: str
    source: str | int  # path, URL, or webcam index


@app.post("/streams/add", status_code=201)
def add_stream(req: StreamRequest):
    manager.add_stream(req.stream_id, req.source)
    return {"message": f"Stream '{req.stream_id}' added.", "source": req.source}


@app.delete("/streams/{stream_id}")
def remove_stream(stream_id: str):
    manager.remove_stream(stream_id)
    return {"message": f"Stream '{stream_id}' removed."}


@app.get("/streams")
def list_streams():
    return {"streams": manager.list_streams()}


@app.get("/streams/{stream_id}/detections")
def get_detections(stream_id: str):
    result = manager.get_result(stream_id)
    if result is None:
        raise HTTPException(404, f"Stream '{stream_id}' not found or no frames yet.")
    dets = result["detections"]
    alerts = alert_engine.evaluate(stream_id, dets)
    return {
        "stream_id": stream_id,
        "fps": result["fps"],
        "detection_count": len(dets),
        "detections": dets,
        "alerts_fired": len(alerts),
    }


@app.get("/streams/{stream_id}/stream")
def mjpeg_stream(stream_id: str):
    def generate():
        while True:
            result = manager.get_result(stream_id)
            if result is None or result.get("frame") is None:
                continue
            _, buf = cv2.imencode(".jpg", result["frame"], [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/alerts")
def get_alerts(n: int = 50):
    return {"alerts": alert_engine.get_recent(n)}


@app.get("/health")
def health():
    return {"status": "ok", "active_streams": len(manager.list_streams())}


@app.on_event("shutdown")
def shutdown():
    manager.shutdown()
