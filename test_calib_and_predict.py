# test_calib_and_predict.py
import joblib, json
from predict_pneumonia_fixed import predict_image

# 1️⃣ Check calibrator type
cal = joblib.load(r"D:\Pneumonia\meta_calibrator.joblib")
print("Calibrator loaded directly:", type(cal))
print("Has predict_proba?:", hasattr(cal, "predict_proba"))
print("Has predict?:", hasattr(cal, "predict"))

# 2️⃣ Run test images
normal = r"D:\Pneumonia\archive\chest_xray\test\NORMAL\IM-0001-0001.jpeg"
pne = r"D:\Pneumonia\archive\chest_xray\test\PNEUMONIA\person100_bacteria_481.jpeg"

print("\n=== NORMAL ===")
print(json.dumps(predict_image(normal, verbose=False), indent=2))

print("\n=== PNEUMONIA ===")
print(json.dumps(predict_image(pne, verbose=False), indent=2))
