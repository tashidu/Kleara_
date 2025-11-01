import os

# Base project folder
base_folder = "kleara_ai_backend"

# Folder structure
folders = [
    "app",
    "app/api",
    "app/api/v1",
    "app/api/v1/endpoints",
    "app/services",
    "app/models",
    "app/schemas",
    "app/core",
    "data_collection",
    "training"
]

# Files to create (empty placeholders)
files = [
    "app/main.py",
    "app/core/config.py",
    "app/schemas/translation.py",
    "app/schemas/emotion.py",
    "app/api/v1/endpoints/translation.py",
    "app/api/v1/endpoints/emotion.py",
    "app/api/v1/endpoints/agents.py",
    "requirements.txt",
    ".env",
    ".gitignore"
]

# Create folders
for folder in folders:
    path = os.path.join(base_folder, folder)
    os.makedirs(path, exist_ok=True)
    print(f"Created folder: {path}")

# Create empty files
for file in files:
    path = os.path.join(base_folder, file)
    with open(path, "w") as f:
        pass
    print(f"Created file: {path}")

# Optional: Placeholders for model files
model_files = ["sign_model.h5", "emotion_model.h5"]
for model_file in model_files:
    path = os.path.join(base_folder, "app/models", model_file)
    with open(path, "w") as f:
        pass
    print(f"Created placeholder model file: {path}")

print("\n✅ Project structure created successfully!")
