from fastapi import APIRouter, WebSocket
from app.services.emotion_detector import EmotionDetector
import asyncio
import json

router = APIRouter()

# Initialize the emotion detector once
detector = EmotionDetector()

@router.websocket("/ws/emotion")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_text()
            # Expecting base64 image string from client
            result = detector.predict_from_base64(data)
            await ws.send_text(json.dumps(result))
    except Exception as e:
        await ws.close()
