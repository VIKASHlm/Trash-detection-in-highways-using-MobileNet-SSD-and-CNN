import requests
import os
from tqdm import tqdm

# URL for the yolov4-tiny.weights file
url = "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights"

# Define the path where cvlib expects the file
home_dir = os.path.expanduser("~")
cvlib_dir = os.path.join(home_dir, ".cvlib", "models")
os.makedirs(cvlib_dir, exist_ok=True)
weights_path = os.path.join(cvlib_dir, "yolov4-tiny.weights")

# --- Delete the old file to ensure a clean start ---
if os.path.exists(weights_path):
    print(f"Deleting existing file at {weights_path}")
    os.remove(weights_path)

print(f"Starting download of yolov4-tiny.weights...")

try:
    # --- Download the file with a progress bar ---
    response = requests.get(url, stream=True)
    response.raise_for_status()  # This will check for download errors

    total_size = int(response.headers.get('content-length', 0))
    
    with open(weights_path, 'wb') as file, tqdm(
            desc="Downloading weights",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

    print("\nDownload complete! The weights file has been saved successfully.")
    print("Please run your main 'program.py' script now.")

except Exception as e:
    print(f"\nAn error occurred during download: {e}")