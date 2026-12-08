import os
import torch

# Konfigurasi Model & Training
# Pilihan model pretrain (cukup ganti MODEL_NAME):
# - "google/vit-base-patch16-224-in21k"
# - "microsoft/swin-base-patch4-window7-224-in22k"
# - "facebook/convnext-base-224-22k"
# - "microsoft/resnet-50"
# - "google/efficientnet-b0"
# - "google/mobilenet_v2_1.0_224"
MODEL_NAME = os.getenv("MODEL_NAME", "facebook/convnext-base-224-22k")
MODEL_SLUG = MODEL_NAME.split("/")[-1]

# Path relatif terhadap root proyek
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "standardized_256")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", f"checkpoints-{MODEL_SLUG}")
FINAL_MODEL_DIR = os.path.join(BASE_DIR, "outputs", f"{MODEL_SLUG}-standardized256-final")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", f"plots-{MODEL_SLUG}")
SEED = 42
BATCH_SIZE = 16          # Lebih aman untuk VRAM GPU laptop (4GB-8GB)
LEARNING_RATE = 3e-5
NUM_EPOCHS = 10
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# Deteksi otomatis kemampuan presisi hardware GPU (BF16 native butuh Ampere CC >= 8.0, T4 CC 7.5 pakai FP16)
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
USE_FP16 = torch.cuda.is_available() and not USE_BF16
