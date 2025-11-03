
import cv2
from app.services.sign_language_detector import SignLanguageDetector

# Use DirectShow backend on Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
detector = SignLanguageDetector()

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame. Exiting ...")
        break

    # Make detections
    results, image = detector.process_frame(frame)

    if results.pose_landmarks:
        print(f"Pose landmarks: {len(results.pose_landmarks.landmark)}")
    if results.face_landmarks:
        print(f"Face landmarks: {len(results.face_landmarks.landmark)}")
    if results.left_hand_landmarks:
        print(f"Left hand landmarks: {len(results.left_hand_landmarks.landmark)}")
    if results.right_hand_landmarks:
        print(f"Right hand landmarks: {len(results.right_hand_landmarks.landmark)}")

    prediction = detector.predict(results)

    # Display the prediction
    cv2.putText(image, prediction, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Display the frame
    cv2.imshow('Live Sign Language Detection', image)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
