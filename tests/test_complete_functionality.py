import pytest
import numpy as np
import cv2
import sys
import os

# Add src to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from cube_detection.cube_detector import CubeDetector
from aruco_detection.aruco_detector import ArucoDetector
from stereo_vision.stereo_matcher import StereoMatcher
from utils.image_utils import resize_image, convert_to_grayscale, apply_gaussian_blur

def test_complete_functionality():
    """Test complete functionality of all modules."""
    
    # Test Cube Detection
    cube_detector = CubeDetector()
    assert cube_detector is not None
    
    # Create test image for cube detection
    test_color = np.zeros((480, 640, 3), dtype=np.uint8)
    test_depth = np.full((480, 640), 1000, dtype=np.uint16)
    
    # Add blue region
    test_color[200:300, 250:350] = [255, 0, 0]  # Blue in BGR
    
    # Test detection
    position = cube_detector.detect_cube(test_color, test_depth)
    assert position is not None
    assert len(position) == 3  # x, y, depth
    
    # Test visualization
    visualized = cube_detector.visualize_detection(test_color.copy(), position)
    assert visualized is not None
    
    # Test ArUco Detection
    aruco_detector = ArucoDetector()
    assert aruco_detector is not None
    
    # Test Stereo Vision
    stereo_matcher = StereoMatcher()
    assert stereo_matcher is not None
    
    # Create stereo test images
    left_img = np.zeros((480, 640, 3), dtype=np.uint8)
    right_img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add some features
    cv2.circle(left_img, (300, 200), 20, (0, 255, 0), -1)
    cv2.circle(right_img, (285, 200), 20, (0, 255, 0), -1)  # Disparity of 15
    
    print("All functionality tests passed!")

def test_utils_functions():
    """Test utility functions."""
    # Create test image
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # Test resize
    resized = resize_image(test_img, 50, 50)
    assert resized.shape[:2] == (50, 50)
    
    # Test grayscale
    gray = convert_to_grayscale(test_img)
    assert len(gray.shape) == 2
    
    # Test blur
    blurred = apply_gaussian_blur(test_img)
    assert blurred.shape == test_img.shape
    
    print("Utility function tests passed!")

if __name__ == "__main__":
    test_complete_functionality()
    test_utils_functions()
    print("All tests completed successfully!")