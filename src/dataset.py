import torch
from datasets import load_dataset
from torchvision.transforms import (
    ColorJitter, Compose, Normalize, RandomHorizontalFlip,
    RandomRotation, RandomResizedCrop, Resize, ToTensor
)
from transformers import AutoImageProcessor

try:
    from src import config
except ImportError:
    import config


def prepare_datasets():
    processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
    normalize = Normalize(mean=processor.image_mean, std=processor.image_std)
    size = processor.size.get("height", processor.size.get("shortest_edge", 224))

    # Muat gambar berdasarkan sub-folder kelas
    raw_dataset = load_dataset("imagefolder", data_dir=config.DATA_DIR)

    # Bagi 80% Train, 10% Validation, 10% Test secara stratified
    train_test = raw_dataset["train"].train_test_split(
        test_size=0.2, seed=config.SEED, stratify_by_column="label"
    )
    val_test = train_test["test"].train_test_split(
        test_size=0.5, seed=config.SEED, stratify_by_column="label"
    )

    datasets = {
        "train": train_test["train"],
        "validation": val_test["train"],
        "test": val_test["test"],
    }

    labels = datasets["train"].features["label"].names
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}

    train_transforms = Compose([
        RandomRotation(15),
        RandomResizedCrop(size, scale=(0.8, 1.0)),
        RandomHorizontalFlip(),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ToTensor(),
        normalize,
    ])

    val_transforms = Compose([
        Resize((size, size)),
        ToTensor(),
        normalize,
    ])

    def preprocess_train(examples):
        examples["pixel_values"] = [
            train_transforms(img.convert("RGB")) for img in examples["image"]
        ]
        return examples

    def preprocess_val(examples):
        examples["pixel_values"] = [
            val_transforms(img.convert("RGB")) for img in examples["image"]
        ]
        return examples

    datasets["train"].set_transform(preprocess_train)
    datasets["validation"].set_transform(preprocess_val)
    datasets["test"].set_transform(preprocess_val)

    return datasets, processor, labels, label2id, id2label


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}
