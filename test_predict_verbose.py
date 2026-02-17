# test_predict_verbose.py
import requests
from pathlib import Path, PureWindowsPath
import sys, traceback, time

path = Path(r"D:\New folder\PNEUMONITIS 4.jpg")
print("File exists:", path.exists(), "->", path)
if not path.exists():
    sys.exit("File not found, check path.")

url = "http://127.0.0.1:5000/predict"
print("Sending POST to", url)
try:
    with open(path, "rb") as f:
        files = {"image": (path.name, f, "image/jpeg")}
        start = time.time()
        r = requests.post(url, files=files, timeout=180)
        elapsed = time.time() - start
    print("Request done. Time (s):", round(elapsed,2))
    print("Status code:", r.status_code)
    try:
        print("Response (JSON):", r.json())
    except Exception:
        print("Response text:", r.text)
except Exception as e:
    print("EXCEPTION during request:")
    traceback.print_exc()
