"""Every constant of the study in one place: sources, hashes, rounds, training budget."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
CHECKPOINTS = DATA / "checkpoints"
TORCH_HOME = DATA / "torch"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
LABELS_CSV = ROOT / "labels.csv"
MANIFEST_CSV = ROOT / "manifest.csv"
EXCLUDED_CSV = ROOT / "excluded.csv"
METRICS_JSON = RESULTS / "metrics.json"
FIGURES_SHA = RESULTS / "figures.sha256"
FIGURES_DIR = ROOT / "figures"

# --- Sources (first download 2026-12-07) ------------------------------------
# iBean: the Google Storage links in the iBean README answered 403 on
# 2026-12-07, so the zips come from the Hugging Face copy that the same README
# links ("Now also available here on huggingface"), pinned to one commit.
IBEAN_HF_COMMIT = "27aa014ce09b193e1a6f58112d4a66e0eddb69c5"
IBEAN_URL = "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/{commit}/data/{name}.zip"
IBEAN_ZIPS = {
    "test": "ca67b15d960d1e2fd9d23fd8498ce86818ead90755c630a43baf19ec4af09312",
    "train": "284fe8456ce20687f4367ae7ad94a64577e7f9fde2c2c6b1c74340ab5dc82715",
    "validation": "90b7aa1c26d91d9afff07a30bbc67a5ea34f1f1397f068d8675be09d7d0c602d",
}
PLANTDOC_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset"
PLANTDOC_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")

# --- Manifest -----------------------------------------------------------------
PHASH_MAX_DISTANCE = 6      # Hamming distance (of 64 bits) that joins two images
TEST_FRACTION = 0.20        # of each label's images, whole clusters at a time
SPLIT_SALT = "ds-2-test-v1" # changing it would build a different test set
SMALL_TEST_CLASS = 10       # fewer test images than this: flagged on the page

# --- Simulated growth -----------------------------------------------------------
# A crop arrives in one round with FIRST_SHARE of its training images; the rest
# of its images arrive one round later (more photos of classes already seen).
ROUND_CROPS = {
    1: ("bean",),
    2: ("potato", "tomato"),
    3: ("bell_pepper", "corn", "soybean", "squash"),
    4: ("apple", "blueberry", "cherry", "grape", "peach", "raspberry", "strawberry"),
}
FIRST_SHARE = 0.6
ROUNDS = tuple(sorted(ROUND_CROPS))
FINAL_ROUND = ROUNDS[-1]

# --- Models and training budget (fixed before the first run) ---------------------
MODELS = ("convnext_tiny", "swin_t")
CACHE_SIDE = 256            # shorter side of the on-disk cache
INPUT_SIZE = 224
EPOCHS = 10
BATCH_SIZE = 32             # halved on CUDA out-of-memory, the batch used is recorded
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 1
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 2
SEEDS = (0, 1, 2)           # all three at the final round, seed 0 elsewhere
MIN_AVAILABLE_MB = 1500     # stop before a round if less RAM is available
CPU_THREADS = 4             # CPU inference timing, batch 1
CPU_TIMING_RUNS = 50

# Every run starts from this budget; a "setup" adds named changes on top of it.
BASE_SETUP = {
    "epochs": EPOCHS,
    "input_size": INPUT_SIZE,
    "crop_scale_min": 0.5,
    "color_jitter": 0.2,
    "vertical_flip": False,
    "rotation": 0,
    "label_smoothing": LABEL_SMOOTHING,
    "learning_rate": LEARNING_RATE,
}

# --- Error analysis (follow-up) --------------------------------------------------
# Changes are judged on a validation split of the final round's training images,
# whole near-duplicate clusters at a time; the fixed test set is not used for this.
VAL_FRACTION = 0.20
# At most three changes, each named after a finding of the error analysis (see the
# findings below), tried in this order. A change is kept only if it beats the setup
# kept so far by more than that setup's seed range, for both models.
CHANGES: dict[str, dict] = {
    "aug": {
        "finding": "errors gather on photos unlike the training majority: wide shots, studio or stock backgrounds, odd orientation",
        "overrides": {"crop_scale_min": 0.25, "vertical_flip": True, "rotation": 20},
    },
    "res256": {
        "finding": "the most confused pairs are look-alike small lesions on the same crop",
        "overrides": {"input_size": 256},
    },
    "epochs20": {
        "finding": "training loss is still falling when the 10-epoch schedule ends",
        "overrides": {"epochs": 20},
    },
}

# --- Detailed analysis ---------------------------------------------------------
# The confusion matrix, the confused pairs and the per-class recall table show one
# model, fixed here; no code selects it. History: the first run picked it as the
# model with the higher mean test macro-F1 at round 4 (0.762 vs 0.759, inside both
# seed ranges), which let the test set make a choice. That choice was corrected: on
# the validation split the two models are tied (macro-F1 0.720 and 0.721), so the
# choice is arbitrary; it stays on ConvNeXt-Tiny so the published detail is unchanged.
# The retrain-vs-fine-tune experiment runs for both models and depends on no choice.
DETAIL_MODEL = "convnext_tiny"
CONFUSION_WEAKEST = 15      # the confusion figure shows the classes with the lowest mean recall

# --- Reproducibility check ------------------------------------------------------
# check_retrain.py re-trains round 4, seed 0, for each model and accepts the
# result if accuracy and macro-F1 are within this distance of metrics.json.
RETRAIN_TOLERANCE = 0.03

ROUND_DIGITS = 4
