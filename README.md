# RealSense Vision Toolkit

A toolkit for computer vision tasks using Intel RealSense cameras.

## Features
- Cube detection using color-based segmentation
- ArUco marker detection and pose estimation
- Stereo vision capabilities
- Camera calibration tools
- Robot integration with RoboDK

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/RealSense-Vision-Toolkit.git    
   cd RealSense-Vision-Toolkit
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main application:
```bash
python src/main.py
```

Run the demo:
```bash
python demo.py
```

## Project Structure

```
RealSense-Vision-Toolkit/
├── README.md
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   ├── cube_detection/
│   │   ├── __init__.py
│   │   ├── cube_detector.py
│   │   ├── color_based_detection.py
│   │   └── examples/
│   │       ├── basic_detection.py
│   │       ├── depth_estimation.py
│   │       └── advanced_detection.py
│   ├── aruco_detection/
│   │   ├── __init__.py
│   │   ├── aruco_detector.py
│   │   ├── filtered_detector.py
│   │   └── examples/
│   │       ├── basic_aruco.py
│   │       ├── pose_estimation.py
│   │       └── board_detection.py
│   ├── calibration/
│   │   ├── __init__.py
│   │   └── camera_calibration.py
│   ├── stereo_vision/
│   │   ├── __init__.py
│   │   ├── stereo_matcher.py
│   │   └── examples/
│   │       ├── infrared_capture.py
│   │       ├── feature_matching.py
│   │       ├── harris_corners.py
│   │       ├── contour_detection.py
│   │       └── fundamental_matrix.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── image_utils.py
│   ├── robot_controller.py
│   └── main.py
├── scripts/
│   ├── capture_images.py
│   └── test_images_rr/
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_cube_detector.py
│   ├── test_main.py
│   ├── test_main_extra.py
│   ├── test_quality.py
│   └── test_robot_controller.py
├── demo.py
└── config/
    └── settings.py
```
