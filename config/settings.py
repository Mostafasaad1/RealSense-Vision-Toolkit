"""
Configuration settings for the RealSense Vision Toolkit
"""

# Camera settings
CAMERA_RESOLUTION = (640, 480)
CAMERA_FPS = 30

# Color detection parameters for blue cube
LOWER_BLUE = (100, 150, 0)
UPPER_BLUE = (140, 255, 255)

# ArUco marker settings
ARUCO_DICT = "DICT_4X4_50"
MARKER_SIZE = 0.05  # meters

# Robot settings
ROBOT_UPDATE_INTERVAL = 0.1  # seconds

# Stereo vision settings
STEREO_NUM_DISPARITIES = 16
STEREO_BLOCK_SIZE = 15

# Calibration settings
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE = 0.025  # meters
