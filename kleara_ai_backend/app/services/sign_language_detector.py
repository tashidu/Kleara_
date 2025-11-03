import mediapipe as mp
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os

class SignLanguageDetector:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.signs = np.array(['cat', 'food', 'help'])
        self.model = Sequential()
        self.model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
        self.model.add(LSTM(128, return_sequences=True, activation='relu'))
        self.model.add(LSTM(64, return_sequences=False, activation='relu'))
        self.model.add(Dense(64, activation='relu'))
        self.model.add(Dense(32, activation='relu'))
        self.model.add(Dense(self.signs.shape[0], activation='softmax'))
        self.model.load_weights(os.path.join(os.path.dirname(__file__), '../models/sign_language_model/model.h5'))
        self.sequence = []
        self.sentence = []
        self.threshold = 0.8

    def process_frame(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = self.holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return results, image

    def predict(self, results):
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        keypoints = np.concatenate([pose, face, lh, rh])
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