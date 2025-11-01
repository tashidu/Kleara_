from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import cv2
from services.emotion_detector import predict_emotion  # your function

router = APIRouter()

# Open webcam
cap = cv2.VideoCapture(0)

def gen_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Resize frame (optional)
            frame = cv2.resize(frame, (640, 480))

            # Predict emotion (you need to implement this function)
            emotion_text = predict_emotion(frame)  # returns string like "happy"

            # Draw rectangle & text
            cv2.putText(frame, emotion_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 255, 0), 2, cv2.LINE_AA)

            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
