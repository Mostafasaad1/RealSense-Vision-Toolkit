import os
import sys

import cv2
import numpy as np
import pytest

# Add src to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture
def sample_image():
    """Create a sample image for testing."""
    # Create a 100x100 blue image
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # Blue channel
    return image


@pytest.fixture
def sample_grayscale_image():
    """Create a sample grayscale image for testing."""
    image = np.zeros((100, 100), dtype=np.uint8)
    image[25:75, 25:75] = 255  # White square in the middle
    return image
