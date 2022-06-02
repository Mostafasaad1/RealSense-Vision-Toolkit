import os
import sys

import pytest

# Add src to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_imports():
    """Test that all modules can be imported."""
    try:
        from aruco_detection.aruco_detector import ArucoDetector
        from aruco_detection.filtered_detector import FilteredArucoDetector
        from calibration.camera_calibration import CameraCalibrator
        from cube_detection.color_based_detection import ColorBasedDetector
        from cube_detection.cube_detector import CubeDetector
        from robot_controller import RobotController
        from stereo_vision.stereo_matcher import StereoMatcher
        from utils.image_utils import (apply_gaussian_blur,
                                       convert_to_grayscale, resize_image)
    except ImportError as e:
        pytest.fail(f"Import failed: {e}")


def test_main_structure():
    """Test that main.py exists and has the expected structure."""
    main_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'main.py')
    assert os.path.exists(main_path), "main.py should exist"
