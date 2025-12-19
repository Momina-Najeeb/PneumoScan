import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.model import build_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

import numpy as np
from PIL import Image

def is_probably_xray(img: Image.Image) -> bool:
    im_rgb = img.convert("RGB").resize((256, 256))
    arr = np.asarray(im_rgb).astype(np.float32) / 255.0

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    # 1) grayscale-likeness: channels should be very similar
    channel_diff = (np.mean(np.abs(r - g)) + np.mean(np.abs(r - b)) + np.mean(np.abs(g - b))) / 3.0

    # 2) saturation: X-rays tend to have very low saturation
    im_hsv = im_rgb.convert("HSV")
    hsv = np.asarray(im_hsv).astype(np.float32) / 255.0
    sat_mean = float(hsv[..., 1].mean())

    # 3) contrast (avoid totally flat images)
    gray = arr.mean(axis=2)
    contrast = float(gray.std())

    
    return (channel_diff < 0.025) and (sat_mean < 0.20) and (contrast > 0.06)

def load_model(model_path: str, class_names):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device

def preprocess_image(img: Image.Image):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tfm(img.convert("RGB")).unsqueeze(0)

@torch.no_grad()
def predict_image(model, device, img: Image.Image, class_names):
    if not is_probably_xray(img):
        return "NOT_XRAY", 1.0, np.array([0.0] * len(class_names))
    x = preprocess_image(img).to(device)
    logits = model(x)
    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(probs.argmax())
    return class_names[pred_idx], float(probs[pred_idx]), probs

if __name__ == "__main__":
    # CLI test
    model_path = "outputs/models/pneumoscan_resnet18.pt"
    class_names = ["NORMAL", "PNEUMONIA"] 
    img_path = input("Enter image path: ").strip()

    print("Model loaded. Reading image...")
    img = Image.open(img_path)
    print("Loading model...")
    model, device = load_model(model_path, class_names)
    print("Image loaded. Predicting...")
    label, conf, probs = predict_image(model, device, img, class_names)

    print(f"Prediction: {label}  (confidence: {conf:.3f})")
    print("Probabilities:", {c: float(p) for c, p in zip(class_names, probs)})
