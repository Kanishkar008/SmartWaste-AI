"""Image validation and Hugging Face preprocessing utilities."""

from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from config import SUPPORTED_IMAGE_EXTENSIONS


class ImagePreprocessingError(ValueError):
    """Raised when an input image cannot be opened, validated, or preprocessed."""


def load_rgb_image(image_input: str | Path | Image.Image) -> Image.Image:
    """Load an image from a file path or PIL Image and return an RGB PIL Image.

    Applies EXIF orientation transposition when present and converts to RGB
    without performing any manual pixel normalization.
    """
    if isinstance(image_input, Image.Image):
        try:
            image_input.load()
            rgb_image = ImageOps.exif_transpose(image_input).convert("RGB")
        except Exception as exc:
            raise ImagePreprocessingError(f"Failed to process PIL image: {exc}") from exc

        if rgb_image.width <= 0 or rgb_image.height <= 0:
            raise ImagePreprocessingError("Input PIL image has invalid zero dimensions.")
        return rgb_image

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if not path.is_file():
            raise ImagePreprocessingError(f"Image path is not a file: {path}")

        if path.suffix and path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ImagePreprocessingError(
                f"Unsupported image extension '{path.suffix}'. "
                f"Supported extensions: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
            )

        try:
            with Image.open(path) as img:
                # Force full decode now so truncated or corrupted files fail immediately
                img.load()
                rgb_image = ImageOps.exif_transpose(img).convert("RGB")
        except UnidentifiedImageError as exc:
            raise ImagePreprocessingError(
                f"Unsupported or corrupted image file '{path}': {exc}"
            ) from exc
        except OSError as exc:
            raise ImagePreprocessingError(
                f"Corrupted or unreadable image file '{path}': {exc}"
            ) from exc

        if rgb_image.width <= 0 or rgb_image.height <= 0:
            raise ImagePreprocessingError(f"Image '{path}' has invalid zero dimensions.")
        return rgb_image

    raise ImagePreprocessingError(
        f"Expected image file path (str/Path) or PIL.Image.Image, got {type(image_input).__name__}."
    )


def preprocess_image(
    image_input: str | Path | Image.Image,
    processor: Any,
) -> dict[str, Any]:
    """Convert an image path or PIL Image into model-ready PyTorch tensors.

    Uses the official Hugging Face image processor for resizing, rescaling,
    normalization, and tensor conversion without extra manual normalization.
    """
    if processor is None:
        raise ImagePreprocessingError("A valid Hugging Face image processor is required.")

    rgb_image = load_rgb_image(image_input)
    try:
        inputs = processor(images=rgb_image, return_tensors="pt")
    except Exception as exc:
        raise ImagePreprocessingError(f"Image processor failed: {exc}") from exc

    if "pixel_values" not in inputs:
        raise ImagePreprocessingError("Processor output is missing 'pixel_values'.")
    return dict(inputs)
