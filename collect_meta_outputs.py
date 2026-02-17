# collect_meta_outputs.py
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" 
from predict_pneumonia_fixed import predict_image

NORMAL_DIR = r"D:\Pneumonia\archive\chest_xray\test\NORMAL"
PNE_DIR = r"D:\Pneumonia\archive\chest_xray\test\PNEUMONIA"   
out = []
for p in sorted(os.listdir(NORMAL_DIR)):
    if not p.lower().endswith(('.png','.jpg','.jpeg')): continue
    path = os.path.join(NORMAL_DIR, p)
    r = predict_image(path, threshold=0.5, verbose=False)
    out.append({"path": path, "label": 0, "meta_prob": float(r["meta_prob"])})

for p in sorted(os.listdir(PNE_DIR)):
    if not p.lower().endswith(('.png','.jpg','.jpeg')): continue
    path = os.path.join(PNE_DIR, p)
    r = predict_image(path, threshold=0.5, verbose=False)
    out.append({"path": path, "label": 1, "meta_prob": float(r["meta_prob"])})

with open("meta_outputs.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved meta outputs to meta_outputs.json; samples:", len(out))
