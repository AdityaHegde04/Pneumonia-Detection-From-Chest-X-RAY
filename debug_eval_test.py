# debug_eval_test.py
import os, csv, json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# adjust these paths to match your project
BASE = r"D:\Pneumonia"
TEST_DIR = os.path.join(BASE, "archive", "chest_xray", "test")
RESULT_CSV = os.path.join(BASE, "test_eval_results.csv")
# import your existing predict function (adapt name if different)
from predict_pneumonia_fixed import predict_image

def iter_test_images(root):
    for cls in ("NORMAL", "PNEUMONIA"):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir): continue
        for f in os.listdir(cls_dir):
            if f.lower().endswith((".png",".jpg",".jpeg")):
                yield os.path.join(cls_dir, f), cls

rows = []
y_true = []
y_pred = []
y_prob = []

for path, true_cls in tqdm(list(iter_test_images(TEST_DIR))):
    r = predict_image(path, verbose=False)   # expects dict -> {'prediction','probability','calibrated_prob'}
    # adapt keys if your function returns different keys
    prob = r.get("calibrated_prob", r.get("calibrated_probability", r.get("calibrated_probabilities", None)))
    if prob is None:
        prob = r.get("meta_prob", r.get("probability", 0.0))
        # ensure scalar
        if isinstance(prob, (list, np.ndarray)):
            prob = float(prob[0])
    pred_label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"

    rows.append([path, true_cls, pred_label, float(prob)])
    y_true.append(1 if true_cls == "PNEUMONIA" else 0)
    y_pred.append(1 if pred_label == "PNEUMONIA" else 0)
    y_prob.append(float(prob))

# write CSV
with open(RESULT_CSV, "w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["path","true","pred","calibrated_prob"])
    writer.writerows(rows)

# print metrics
print("Saved results to:", RESULT_CSV)
print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=["NORMAL","PNEUMONIA"]))
print("Mean prob for true NORMAL:", np.mean([p for t,p in zip(y_true,y_prob) if t==0]))
print("Mean prob for true PNEUMONIA:", np.mean([p for t,p in zip(y_true,y_prob) if t==1]))
