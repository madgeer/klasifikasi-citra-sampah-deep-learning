import os
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForImageClassification, TrainingArguments, Trainer

try:
    from src import config
    from src.dataset import prepare_datasets, collate_fn
except ImportError:
    import config
    from dataset import prepare_datasets, collate_fn


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average="macro")
    f1_weighted = f1_score(labels, predictions, average="weighted")
    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def get_class_weights(train_dataset, num_labels: int) -> torch.Tensor:
    # Ambil kolom label langsung dari tabel Arrow tanpa memicu transformasi gambar
    raw_labels = np.array(train_dataset.data.column("label").to_pylist())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_labels),
        y=raw_labels,
    )
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device, dtype=logits.dtype)
        )
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def plot_class_distribution(train_dataset, labels, class_weights, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    raw_labels = np.array(train_dataset.data.column("label").to_pylist())
    counts = [int(np.sum(raw_labels == i)) for i in range(len(labels))]
    weights = [class_weights[i].item() for i in range(len(labels))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    bars1 = ax1.bar(labels, counts, color="steelblue", edgecolor="black")
    ax1.set_title("Distribusi Jumlah Gambar (Train Split)")
    ax1.set_xlabel("Kelas")
    ax1.set_ylabel("Jumlah Gambar")
    ax1.tick_params(axis="x", rotation=45)
    for bar in bars1:
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
            f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8
        )

    bars2 = ax2.bar(labels, weights, color="coral", edgecolor="black")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Bobot Normal (1.0)")
    ax2.set_title("Bobot Penalti Kelas (Balanced Class Weights)")
    ax2.set_xlabel("Kelas")
    ax2.set_ylabel("Bobot Loss")
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend()
    for bar in bars2:
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
            f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8
        )

    plt.tight_layout()
    save_path = os.path.join(save_dir, "1_class_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Grafik distribusi kelas disimpan ke: {save_path}")


def plot_augmentation_preview(train_dataset, processor, labels, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    raw_table = train_dataset.data
    raw_img = train_dataset.with_format(None)[0]["image"].convert("RGB")
    raw_label = labels[int(raw_table.column("label")[0].as_py())]

    mean = np.array(processor.image_mean).reshape(1, 1, 3)
    std = np.array(processor.image_std).reshape(1, 1, 3)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    axes[0].imshow(raw_img)
    axes[0].set_title(f"Asli (256x256)\nKelas: {raw_label}")
    axes[0].axis("off")

    for i in range(1, 5):
        aug_tensor = train_dataset[0]["pixel_values"]
        aug_img = aug_tensor.permute(1, 2, 0).numpy()
        aug_img = np.clip(aug_img * std + mean, 0, 1)
        axes[i].imshow(aug_img)
        axes[i].set_title(f"Augmentasi #{i}\n(224x224)")
        axes[i].axis("off")

    plt.suptitle("Perbandingan Gambar Asli vs Hasil Preprocessing & Augmentasi", fontsize=12)
    plt.tight_layout()
    save_path = os.path.join(save_dir, "2_augmentation_preview.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Preview augmentasi disimpan ke: {save_path}")


def plot_training_curves(log_history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    train_epochs, train_losses = [], []
    eval_epochs, eval_losses, eval_acc, eval_f1_macro, eval_f1_weighted = [], [], [], [], []

    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry and "epoch" in entry:
            train_epochs.append(entry["epoch"])
            train_losses.append(entry["loss"])
        elif "eval_loss" in entry and "epoch" in entry:
            eval_epochs.append(entry["epoch"])
            eval_losses.append(entry["eval_loss"])
            eval_acc.append(entry.get("eval_accuracy", 0))
            eval_f1_macro.append(entry.get("eval_f1_macro", 0))
            eval_f1_weighted.append(entry.get("eval_f1_weighted", 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    if train_losses:
        ax1.plot(train_epochs, train_losses, label="Train Loss", color="royalblue", alpha=0.8)
    if eval_losses:
        ax1.plot(eval_epochs, eval_losses, "o-", label="Validation Loss", color="crimson", linewidth=2)
    ax1.set_title("Kurva Training vs Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    if eval_epochs:
        ax2.plot(eval_epochs, eval_acc, "s-", label="Validation Accuracy", color="seagreen")
        ax2.plot(eval_epochs, eval_f1_macro, "o-", label="Validation F1-Macro", color="darkorange", linewidth=2)
        ax2.plot(eval_epochs, eval_f1_weighted, "^--", label="Validation F1-Weighted", color="purple")
    ax2.set_title("Perkembangan Metrik Evaluasi per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Skor (0 - 1)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, "3_training_curves.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Grafik kurva training disimpan ke: {save_path}")


def plot_confusion_matrix(y_true, y_pred, labels, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", ax=ax, xticks_rotation=45, values_format="d")
    ax.set_title(f"Confusion Matrix - Test Set ({config.MODEL_SLUG})")
    plt.tight_layout()
    save_path = os.path.join(save_dir, "4_confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Confusion matrix disimpan ke: {save_path}")


def main():
    print(f"Memuat dan memproses dataset dari {config.DATA_DIR}...")
    datasets, processor, labels, label2id, id2label = prepare_datasets()
    print(f"Kelas terdeteksi ({len(labels)}): {labels}")

    class_weights = get_class_weights(datasets["train"], len(labels))
    weight_info = {labels[i]: round(class_weights[i].item(), 3) for i in range(len(labels))}
    print(f"Bobot kelas (balanced): {weight_info}")

    plot_class_distribution(datasets["train"], labels, class_weights, config.PLOTS_DIR)
    plot_augmentation_preview(datasets["train"], processor, labels, config.PLOTS_DIR)

    model = AutoModelForImageClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        num_train_epochs=config.NUM_EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_RATIO,
        load_best_model_at_end=False,
        bf16=config.USE_BF16,
        fp16=config.USE_FP16,
        logging_steps=10,
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        compute_metrics=compute_metrics,
        data_collator=collate_fn,
    )

    print(f"Memulai proses fine-tuning {config.MODEL_NAME}...")
    trainer.train()

    plot_training_curves(trainer.state.log_history, config.PLOTS_DIR)

    print("\nEvaluasi pada Test Set:")
    test_Output = trainer.predict(datasets["test"])
    print(test_Output.metrics)

    test_preds = np.argmax(test_Output.predictions, axis=-1)
    print("\nLaporan Klasifikasi Per Kelas (Test Set):")
    print(
        classification_report(
            test_Output.label_ids,
            test_preds,
            target_names=labels,
            digits=4,
        )
    )

    plot_confusion_matrix(test_Output.label_ids, test_preds, labels, config.PLOTS_DIR)

    print(f"\nMenyimpan model terbaik ke {config.FINAL_MODEL_DIR}...")
    trainer.save_model(config.FINAL_MODEL_DIR)
    processor.save_pretrained(config.FINAL_MODEL_DIR)
    print("Selesai!")


if __name__ == "__main__":
    main()
