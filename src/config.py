"""Central configuration for the Automated Plant Disease Detection project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
SAMPLE_IMAGES_DIR = OUTPUTS_DIR / "sample_images"
DOCS_DIR = PROJECT_ROOT / "docs"

# Dataset identifiers
HF_DATASET_REPO = "BrandonFors/Plant-Diseases-PlantVillage-Dataset"
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/emmarex/plantdisease"

# Image preprocessing constants
IMAGE_SIZE = 224
BASELINE_IMAGE_SIZE = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Official 38 PlantVillage class names (index-aligned with HF dataset labels)
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

NUM_CLASSES = len(CLASS_NAMES)


def format_class_name(raw_label: str) -> tuple[str, str]:
    """Convert raw PlantVillage folder label into (crop, condition)."""
    parts = raw_label.split("___")
    crop = parts[0].replace("_", " ").replace("(including sour)", "").replace("(maize)", "(Maize)").strip()
    crop = crop.replace(", ", " ").replace("Pepper bell", "Bell Pepper").strip()
    condition = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Unknown"
    if condition.lower() == "healthy":
        condition = "Healthy"
    else:
        condition = condition.replace("Haunglongbing", "Huanglongbing").strip()
    return crop, condition


def display_label(raw_label: str) -> str:
    """Human-readable label like 'Tomato — Late blight'."""
    crop, condition = format_class_name(raw_label)
    return f"{crop} — {condition}"


def ensure_dirs() -> None:
    """Create all project output directories if they do not exist."""
    for d in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        SAMPLE_IMAGES_DIR,
        DOCS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
