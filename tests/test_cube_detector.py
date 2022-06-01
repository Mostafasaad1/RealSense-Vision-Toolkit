import pytest
import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from cube_detection.cube_detector import CubeDetector
from cube_detection.color_based_detection import ColorBasedDetector

def test_cube_detector_initialization():
    """Test CubeDetector initialization."""
    detector = CubeDetector()
    assert detector is not None
    assert hasattr(detector, 'lower_bound')
    assert hasattr(detector, 'upper_bound')

def test_color_based_detector_initialization():
    """Test ColorBasedDetector initialization."""
    detector = ColorBasedDetector()
    assert detector is not None
    assert hasattr(detector, 'lower_bound')
    assert hasattr(detector, 'upper_bound')

def test_color_based_detection():
    """Test color-based object detection."""
    detector = ColorBasedDetector()
    
    # Create a test image with a blue object
    test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    test_image[30:70, 30:70] = [255, 0, 0]  # Blue square
    
    # Convert BGR to HSV for testing
    hsv_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2HSV)
    
    # Test detection with blue color range
    detector.lower_bound = np.array([100, 50, 50])
    detector.upper_bound = np.array([130, 255, 255])
    
    position = detector.detect_object(test_image)
    # We expect a position to be detected
    assert position is not None

def test_no_detection():
    """Test detection when no object is present."""
    detector = ColorBasedDetector()
    
    # Create a test image with no matching color
    test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    test_image[:, :] = [0, 0, 255]  # Red image
    
    # Look for blue
    detector.lower_bound = np.array([100, 50, 50])
    detector.upper_bound = np.array([130, 255, 255])
    
    position = detector.detect_object(test_image)
    # We expect no position to be detected
    assert position is None
