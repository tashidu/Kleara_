import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, CLIPVisionModel
from safetensors.torch import load_file
import torch.nn.functional as F
import os
import base64
import io

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The class names must be in alphabetical order as used during training
CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(CLASS_NAMES)

# --- Define the Model Architecture ---
class ClipClassifier(nn.Module):
    def __init__(self, vision_model, num_classes):
        super(ClipClassifier, self).__init__()
        self.vision_model = vision_model
        self.classifier = nn.Linear(vision_model.config.hidden_size, num_classes)

    def forward(self, pixel_values):
        outputs = self.vision_model(pixel_values=pixel_values)
        image_features = outputs.pooler_output
        logits = self.classifier(image_features)
        return logits

class EmotionDetector:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "..", "models", "clip_face_expression", "emotion_model.safetensors")

        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
        vision_model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE)

        self.model = ClipClassifier(vision_model, NUM_CLASSES).to(DEVICE)
        
        state_dict = load_file(model_path, device=DEVICE)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_from_pil(self, image: Image.Image):
        with torch.no_grad():
            processed_image = self.processor(images=image, return_tensors="pt")['pixel_values'].to(DEVICE)
            logits = self.model(processed_image)
            probabilities = F.softmax(logits, dim=1)
            top_prob, top_idx = torch.max(probabilities, 1)
            predicted_class = CLASS_NAMES[top_idx.item()]

        return {"emotion": predicted_class, "confidence": top_prob.item()}

    def predict_from_base64(self, b64_string: str):
        if "," in b64_string:
            b64_string = b64_string.split(',')[1]
        
        img_data = base64.b64decode(b64_string)
        img_pil = Image.open(io.BytesIO(img_data))
        return self.predict_from_pil(img_pil)