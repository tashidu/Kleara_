from huggingface_hub import snapshot_download
import os

# Hugging Face model repo
REPO_ID = "prithivMLmods/Alphabet-Sign-Language-Detection"

# Local directory to save the model
LOCAL_DIR = "app/models/alphabet_sign_model"

# Create directory if not exists
os.makedirs(LOCAL_DIR, exist_ok=True)

print("📦 Downloading model from Hugging Face...")
snapshot_download(repo_id=REPO_ID, local_dir=LOCAL_DIR, repo_type="model")
print(f"✅ Model successfully downloaded to: {LOCAL_DIR}")
