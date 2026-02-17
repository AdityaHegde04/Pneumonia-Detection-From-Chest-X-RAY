# test_predict.py
import requests
from pathlib import Path

path = Path(r"D:\New folder\PNEUMONITIS 4.jpg")
assert path.exists(), f"File not found: {path}"

url = "http://127.0.0.1:5000/predict"
with open(path, "rb") as f:
    files = {"image": (path.name, f, "image/jpeg")}
    print("Sending request to", url)
    r = requests.post(url, files=files, timeout=120)
    print("Status:", r.status_code)
    try:
        print("Response JSON:", r.json())
    except Exception:
        print("Response text:", r.text)
