from fastapi import APIRouter, WebSocket
from app.services.sign_language_detector import SignLanguageDetector
import asyncio
import json
import base64
import numpy as np
import cv2

router = APIRouter()

detector = SignLanguageDetector()

@router.websocket("/ws/sign_language")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_text()
            # Expecting base64 image string from client
            
            if "," in data:
                data = data.split(',')[1]
            
            img_data = base64.b64decode(data)
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            results, image = detector.process_frame(frame)
            prediction = detector.predict(results)

            await ws.send_text(json.dumps({"prediction": prediction}))

    except Exception as e:
        print(e)
        await ws.close()
