"""Command-line entrypoint for SmartWaste AI waste image classification (Phase 1)."""

import argparse
import sys

from config import CONFIDENCE_THRESHOLD
from model import ModelLoadError
from utils.prediction import predict_image
from utils.preprocessing import ImagePreprocessingError


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="SmartWaste AI (Phase 1): Classify a waste image into 6 categories."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input waste image file.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Optional compute device override (defaults to CUDA if available, else CPU).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Low-confidence warning threshold in [0, 1] (default: {CONFIDENCE_THRESHOLD}).",
    )
    return parser.parse_args()


def main() -> int:
    """Run image classification from CLI arguments and print formatted results."""
    args = parse_args()

    try:
        result = predict_image(
            image_input=args.image,
            device=args.device,
            confidence_threshold=args.threshold,
        )
    except (FileNotFoundError, ImagePreprocessingError, ModelLoadError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Predicted Category: {result['predicted_category']}")
    print(f"Confidence: {result['confidence']:.4f} ({result['confidence'] * 100:.2f}%)")
    print(f"Inference Time: {result['inference_time_ms']:.2f} ms")
    print()
    print("Class Probabilities:")
    for category, probability in result["class_probabilities"].items():
        print(f"{category}: {probability:.4f} ({probability * 100:.2f}%)")

    if result["is_low_confidence"] and result["warning"]:
        print()
        print(f"Warning: {result['warning']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
