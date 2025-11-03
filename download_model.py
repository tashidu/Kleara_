
import urllib.request
import os

url = "https://github.com/AvishakeAdhikary/Realtime-Sign-Language-Detection-Using-LSTM-Model/raw/main/model.h5"
output_dir = "d:\\Hackx\\Kleara\\Kleara_\\kleara_ai_backend\\app\\models\\sign_language_model"
output_path = os.path.join(output_dir, "model.h5")

os.makedirs(output_dir, exist_ok=True)

urllib.request.urlretrieve(url, output_path)

print(f"Model downloaded to {output_path}")
