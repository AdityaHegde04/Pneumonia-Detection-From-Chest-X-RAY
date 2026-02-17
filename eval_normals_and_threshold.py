# eval_normals_and_threshold.py
import os, numpy as np
from predict_pneumonia_fixed import predict_image

NORMAL_DIR = r"D:\Pneumonia\known_normals"   # folder of known Normal X-rays
paths = [os.path.join(NORMAL_DIR,f) for f in os.listdir(NORMAL_DIR)
         if f.lower().endswith(('.png','.jpg','.jpeg'))]

if not paths:
    raise SystemExit("Put some normal X-rays into " + NORMAL_DIR)

probs = []
for p in paths:
    r = predict_image(p, threshold=0.5, verbose=False)
    probs.append(float(r['meta_prob']))

probs = np.array(probs)
fp_rate_at_05 = (probs >= 0.5).mean()
suggested_threshold = float(np.percentile(probs, 95))  # 95th percentile

print(f"Samples: {len(probs)}")
print(f"False positive rate at 0.5 threshold: {fp_rate_at_05:.3f}")
print(f"Suggested threshold (95th percentile on normals): {suggested_threshold:.4f}")
print("Top 10 probs on normal set:", sorted(probs.tolist(), reverse=True)[:10])
