# D:\Pneumonia\eval_calibration.py
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import os, json, numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
from predict_pneumonia_fixed import predict_image    # uses calibrator

VAL_DIR = r"D:\Pneumonia\archive\chest_xray\val"

def compute_ece(probs, labels, n_bins=15):
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo,hi = bins[i],bins[i+1]
        mask = (probs>lo)&(probs<=hi)
        if mask.sum()==0: continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum()/probs.shape[0]) * abs(acc-conf)
    return ece

xs, ys = [], []
for p in sorted(os.listdir(os.path.join(VAL_DIR, "NORMAL"))):
    xs.append(os.path.join(VAL_DIR,"NORMAL",p)); ys.append(0)
for p in sorted(os.listdir(os.path.join(VAL_DIR, "PNEUMONIA"))):
    xs.append(os.path.join(VAL_DIR,"PNEUMONIA",p)); ys.append(1)

probs, preds = [], []
for i,p in enumerate(xs):
    r = predict_image(p, verbose=False, debug=False)
    probs.append(r["meta_prob"])
    preds.append(r["label"])
probs = np.array(probs); preds = np.array(preds); ys = np.array(ys)

print("Accuracy:", accuracy_score(ys, preds))
print("Confusion matrix:\\n", confusion_matrix(ys, preds))
print("ECE:", compute_ece(probs, ys))
