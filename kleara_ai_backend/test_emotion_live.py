import cv2
import base64
from PIL import Image
from app.services.emotion_detector import EmotionDetector

# Initialize model
detector = EmotionDetector()

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to PIL image
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)

    # Predict emotion
    result = detector.predict_from_pil(pil_img)
    print(f"Detected Emotion: {result['emotion']} | Confidence: {result['confidence']:.2f}")

    # Display webcam with predicted emotion
    cv2.putText(frame, f"{result['emotion']} ({result['confidence']*100:.1f}%)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Live Emotion Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
