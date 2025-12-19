import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from src.data import get_loaders
from src.model import build_model


@torch.no_grad()
def main():
    data_dir = "data/chest_xray"
    model_path = "outputs/models/pneumoscan_resnet18.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    _, _, test_loader, classes = get_loaders(data_dir, batch_size=32, num_workers=2)

    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds, all_labels = [], []

    for x, y in test_loader:
        x = x.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(values_format="d")
    plt.title("PneumoScan - Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
