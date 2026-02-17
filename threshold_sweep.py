# threshold_sweep.py
import csv, numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import os
BASE=r"D:\\Pneumonia"
CSV=os.path.join(BASE,"test_eval_results.csv")  # produced by your previous run
out=os.path.join(BASE,"threshold_sweep.csv")

rows=[]
paths=[]
y_true=[]
probs=[]
with open(CSV, newline='', encoding='utf8') as f:
    r = csv.DictReader(f)
    for rr in r:
        paths.append(rr["path"])
        y_true.append(1 if rr["true"]=="PNEUMONIA" else 0)
        probs.append(float(rr["calibrated_prob"]))

y_true = np.array(y_true); probs = np.array(probs)
thresholds = np.linspace(0.1,0.99,90)
for t in thresholds:
    preds = (probs >= t).astype(int)
    p,r,f,_ = precision_recall_fscore_support(y_true, preds, average=None, zero_division=0)
    # p[1] precision for pneumonia, r[1] recall for pneumonia
    acc = (preds==y_true).mean()
    rows.append([t, acc, p[0], r[0], f[0], p[1], r[1], f[1]])

import csv
with open(out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["threshold","acc","prec_normal","rec_normal","f1_normal","prec_pneum","rec_pneum","f1_pneum"])
    writer.writerows(rows)
print("Saved:", out)
# Print a few useful thresholds (e.g. where precision_pneum >= .75 or rec_normal >= .6)
for thr,acc,_,_,_,pp,rrr,ff in rows:
    if pp>=0.75 and rrr>=0.6:
        print("Good candidate thr:", thr, "prec_pneum", pp, "rec_pneum", rrr)
