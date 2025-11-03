from transformers import AutoImageProcessor, SiglipForImageClassification
from PIL import Image
import torch
import cv2
import numpy as np

# This class holds the model and is designed as a singleton to prevent reloading the model.
class SignModel:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(SignModel, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    def __init__(self, model_path=r"D:\Hackx\Kleara\Kleara_\app\models\alphabet_sign_model"):
        # The initialized check prevents re-running the heavyweight __init__ logic.
        if not hasattr(self, 'initialized'):
            self.processor = AutoImageProcessor.from_pretrained(model_path)
            self.model = SiglipForImageClassification.from_pretrained(model_path)
            self.model.eval()
            self.labels = [chr(ord("A") + i) for i in range(26)]
            self.initialized = True

    def predict(self, image: Image.Image):
        """Predicts alphabet sign from a PIL image."""
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
        idx = int(probs.argmax().item())
        return self.labels[idx], float(probs[idx])

# This class manages the state (the word being formed) for a single user session.
class WordFormation:
    def __init__(self, confirmation_frames=10):
        self.word = ""
        self.last_label = ""
        self.streak = 0
        self.CONFIRMATION_FRAMES = confirmation_frames
        self.last_added_label = ""

    def process_label(self, label: str):
        """
        Processes a new predicted label and updates the word.
        A label is appended to the word only after it has been detected for a certain number of consecutive frames.
        To add the same letter twice, a different sign must be shown in between.
        """
        if label == self.last_label:
            self.streak += 1
        else:
            self.last_label = label
            self.streak = 0
            # As soon as a new character is shown, we can allow adding a character again
            self.last_added_label = "" 

        if self.streak >= self.CONFIRMATION_FRAMES:
            # Add the character if it's different from the last one added
            if label != self.last_added_label:
                self.word += label
                self.last_added_label = label
        
        return self.word

    def add_space(self):
        """Adds a space to the word."""
        self.word += " "

    def clear(self):
        """Clears the word."""
        self.word = ""

def real_time_detection():
    """
    Captures video from the webcam, performs real-time alphabet sign detection,
    and displays the results.
    """
    sign_model = SignModel()
    word_formation = WordFormation()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame (stream end?). Exiting ...")
            break

        # Convert the frame to a PIL Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # Predict the sign
        label, confidence = sign_model.predict(pil_image)

        # Process the label to form a word
        current_word = word_formation.process_label(label)

        # Display the prediction and the word
        display_text = f"Prediction: {label} ({confidence:.2f})"
        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Word: {current_word}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Display the resulting frame
        cv2.imshow('Real-time Alphabet Sign Detection', frame)

        # Handle user input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            word_formation.add_space()
        elif key == ord('c'):
            word_formation.clear()

    # When everything done, release the capture
    cap.release()
    cv2.destroyAllWindows()