import cv2
from PIL import Image
from app.services.emotion_detector import EmotionDetector

def main():
    detector = EmotionDetector()
    cap = cv2.VideoCapture(0)  # Open webcam

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB and to PIL Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Predict emotion
            result = detector.predict_from_pil(pil_img)
            emotion = result['emotion']
            confidence = result['confidence']

            # Display results on frame
            cv2.putText(frame,
                        f"{emotion} ({confidence*100:.2f}%)",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA)

            cv2.imshow("FER Demo", frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
