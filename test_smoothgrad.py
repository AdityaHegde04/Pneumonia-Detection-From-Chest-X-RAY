from gradcam import make_smoothgrad_overlay
import cv2, os
IMG = "archive/chest_xray/train/NORMAL/IM-0115-0001.jpeg"
MODEL = "vgg16.h5"
overlay, heat = make_smoothgrad_overlay(IMG, MODEL, preprocess_size=(256,256), n_samples=12, noise_level=0.12)
cv2.imwrite("smoothgrad_out.png", overlay)
print("Wrote smoothgrad_out.png")
