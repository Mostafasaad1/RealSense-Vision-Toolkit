import os
import sys

import numpy as np
import pytest

from utils.image_utils import (apply_gaussian_blur, convert_to_grayscale,
                               resize_image)

# Add src to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_image_utils():
    """Test image utility functions."""
    # Create test image
    test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    # Test resize
    resized = resize_image(test_image, 50, 50)
    assert resized.shape[:2] == (50, 50)

    # Test grayscale conversion
    gray = convert_to_grayscale(test_image)
    assert len(gray.shape) == 2

    # Test gaussian blur
    blurred = apply_gaussian_blur(test_image)
    assert blurred.shape == test_image.shape


def test_edge_cases():
    """Test edge cases for utility functions."""
    # Test with None input
    assert resize_image(None, 50, 50) is None
    assert convert_to_grayscale(None) is None
    assert apply_gaussian_blur(None) is None
