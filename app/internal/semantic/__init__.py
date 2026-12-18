"""UAVTools 2D/3D semantic segmentation and asset preparation package."""
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .taxonomy import (
    CLASS_BY_ID,
    CLASS_BY_KEY,
    FRAMETRAIL_CLASS_TO_LAYER,
    NUM_CLASSES,
    TAXONOMY_V1,
)

__all__ = [
    "CLASS_BY_ID",
    "CLASS_BY_KEY",
    "FRAMETRAIL_CLASS_TO_LAYER",
    "NUM_CLASSES",
    "TAXONOMY_V1",
]
