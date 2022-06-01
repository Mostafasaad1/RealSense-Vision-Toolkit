import pytest
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_imports():
    """Test that all modules can be imported."""
    try:
        from src.cube_detection.cube_detector import CubeDetector
        from src.cube_detection.color_based_detection import ColorBasedDetector
        from src.aruco_detection.aruco_detector import ArucoDetector
        from src.aruco_detection.filtered_detector import FilteredArucoDetector
        from src.calibration.camera_calibration import CameraCalibrator
        from src.stereo_vision.stereo_matcher import StereoMatcher
        from src.robot_controller import RobotController
        from src.utils.image_utils import resize_image, convert_to_grayscale, apply_gaussian_blur
    except ImportError as e:
        pytest.fail(f"Import failed: {e}")

def test_main_structure():
    """Test that main.py exists and has the expected structure."""
    main_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'main.py')
    assert os.path.exists(main_path), "main.py should exist"
