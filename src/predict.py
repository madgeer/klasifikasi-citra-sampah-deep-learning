import os
import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoModelForImageClassification, AutoImageProcessor

try:
    from src import config
except ImportError:
    import config


def predict_image(image_path: str, model_dir: str = config.FINAL_MODEL_DIR, top_k: int = 5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(probs)))
    top_labels = [model.config.id2label[idx.item()] for idx in top_indices]
    top_scores = [p.item() * 100 for p in top_probs]

    pred_label = top_labels[0]
    confidence = top_scores[0]
    print(f"Prediksi: {pred_label} ({confidence:.2f}%)")

    # Visualisasi gambar & Top-K Confidence dengan matplotlib.pyplot
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.imshow(image)
    ax1.set_title(f"Prediksi: {pred_label} ({confidence:.2f}%)")
    ax1.axis("off")

    colors = ["seagreen" if i == 0 else "steelblue" for i in range(len(top_labels))][::-1]
    bars = ax2.barh(top_labels[::-1], top_scores[::-1], color=colors, edgecolor="black")
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("Confidence (%)")
    ax2.set_title(f"Top-{len(top_labels)} Probabilitas Kelas")
    for bar in bars:
        ax2.text(
            bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f}%", va="center", fontsize=9
        )

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "5_prediction_result.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Visualisasi prediksi disimpan ke: {save_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cara pakai: python -m src.predict path/ke/gambar.jpg")
    else:
        predict_image(sys.argv[1])
