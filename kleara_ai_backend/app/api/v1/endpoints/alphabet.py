
from fastapi import APIRouter, WebSocket
from app.services.alphabet_detector import AlphabetDetector
import json
import base64
import numpy as np
import cv2

router = APIRouter()

detector = AlphabetDetector()

@router.websocket("/ws/alphabet_detection")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_text()
            
            if "," in data:
                data = data.split(',')[1]
            
            img_data = base64.b64decode(data)
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            prediction = detector.predict(frame)

            await ws.send_text(json.dumps({"prediction": prediction}))

    except Exception as e:
        print(e)
        await ws.close()
