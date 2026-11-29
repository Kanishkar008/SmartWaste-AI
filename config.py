"""Configuration settings for SmartWaste AI (Phase 1)."""

# Hugging Face pretrained model repository ID
MODEL_ID = "introvoyz045/Trash-Net"

# Expected model architecture verified from Hugging Face config.json
EXPECTED_MODEL_TYPE = "siglip"
EXPECTED_ARCHITECTURES = ("SiglipForImageClassification",)

# The six intended waste classification categories (lowercase for config matching)
EXPECTED_CATEGORIES = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)

# Minimum softmax probability threshold before emitting a low-confidence warning.
# Note: Confidence reflects model logit distribution on a single image, NOT true accuracy.
CONFIDENCE_THRESHOLD = 0.60

# Supported input image file extensions for clear error reporting
SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
)
