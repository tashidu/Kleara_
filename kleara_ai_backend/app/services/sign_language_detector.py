import mediapipe as mp
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

class SignLanguageDetector:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.model = load_model(os.path.join(os.path.dirname(__file__), '../../training/sign_language_model.h5'))
        self.sequence = []
        self.sentence = []
        self.threshold = 0.8
        self.signs = np.array([d for d in os.listdir(os.path.join(os.path.dirname(__file__), '../../MP_Data')) if os.path.isdir(os.path.join(os.path.dirname(__file__), '../../MP_Data', d))])

    def process_frame(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = self.holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return results, image

    def predict(self, results):
        keypoints = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*3)
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        keypoints = np.concatenate([keypoints, face, lh, rh])
        self.sequence.append(keypoints)
        self.sequence = self.sequence[-30:]

        prediction = ""
        if len(self.sequence) == 30:
            res = self.model.predict(np.expand_dims(self.sequence, axis=0))[0]
            
            if res[np.argmax(res)] > self.threshold:
                if len(self.sentence) > 0:
                    if self.signs[np.argmax(res)] != self.sentence[-1]:
                        self.sentence.append(self.signs[np.argmax(res)])
                else:
                    self.sentence.append(self.signs[np.argmax(res)])
            
            if len(self.sentence) > 5:
                self.sentence = self.sentence[-5:]
            
            prediction = ' '.join(self.sentence)

        return prediction

    def __del__(self):
        self.holistic.close()
