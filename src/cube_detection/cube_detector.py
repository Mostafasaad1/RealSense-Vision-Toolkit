import os
import sys

import cv2
import numpy as np

# Try to import RealSense
try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("Warning: pyrealsense2 not available. Using simulation mode.")

# Try relative imports first (for when running as module)
try:
    # from ..utils.image_utils import convert_to_grayscale
    # from ...config.settings import SIMULATE_HARDWARE
    from config.settings import SIMULATE_HARDWARE
    from utils.image_utils import convert_to_grayscale
    RELATIVE_IMPORTS_WORK = True
except ImportError:
    # Fallback to absolute imports (for when running scripts directly)
    RELATIVE_IMPORTS_WORK = False
    try:
        # Add parent directories to path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        sys.path.extend([parent_dir, grandparent_dir])

        from config.settings import SIMULATE_HARDWARE
        from src.utils.image_utils import convert_to_grayscale
    except ImportError:
        # Final fallback - use defaults
        SIMULATE_HARDWARE = True

        def convert_to_grayscale(image):
            if image is None:
                return None
            if len(image.shape) == 3:
                return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return image


class CubeDetector:
    """
    Detects cubes using Intel RealSense camera or simulation.

    Handles color-based detection in HSV space and retrieves depth information.
    """
    def __init__(self, lower_bound=(100, 150, 0), upper_bound=(140, 255, 255)):
        """
        Initialize the CubeDetector with color thresholds.

        Args:
            lower_bound: Lower HSV threshold for color detection
            upper_bound: Upper HSV threshold for color detection
        """
        self.lower_bound = np.array(lower_bound, dtype=np.uint8)
        self.upper_bound = np.array(upper_bound, dtype=np.uint8)

        # Initialize RealSense pipeline or simulation
        self.pipeline = None
        self.use_simulation = SIMULATE_HARDWARE or not REALSENSE_AVAILABLE

        if not self.use_simulation and REALSENSE_AVAILABLE:
            try:
                self.pipeline = rs.pipeline()
                self.config = rs.config()
                self.config.enable_stream(
                    rs.stream.color, 640, 480, rs.format.bgr8, 30)
                self.config.enable_stream(
                    rs.stream.depth, 640, 480, rs.format.z16, 30)
                self.pipeline.start(self.config)
            except Exception as e:
                print(f"Warning: Could not start RealSense camera: {e}")
                self.use_simulation = True
                self.pipeline = None
        else:
            print("Using simulation mode for cube detection")

    def capture_frame(self):
        """
        Capture a frame from the RealSense camera or simulate one.

        Returns:
            tuple: (color_image, depth_image) or (None, None) if failed
        """
        if self.use_simulation:
            return self._simulate_frame()

        if not self.pipeline:
            return None, None

        try:
            # Wait for a coherent pair of frames
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()

            if not depth_frame or not color_frame:
                return None, None

            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            return color_image, depth_image
        except Exception as e:
            print(f"Error capturing frame: {e}")
            return None, None

    def _simulate_frame(self):
        """Simulate a frame for testing without hardware."""
        # Create a simulated scene with a blue cube
        color_image = np.zeros((480, 640, 3), dtype=np.uint8)
        depth_image = np.full(
            (480, 640), 1000, dtype=np.uint16)  # 1 meter depth

        # Add some background
        color_image[100:400, 100:500] = [50, 50, 50]  # Gray background

        # Add a blue cube (simulated)
        cube_x, cube_y = 300, 200
        cube_size = 80
        color_image[
            cube_y - cube_size // 2: cube_y + cube_size // 2,
            cube_x - cube_size // 2: cube_x + cube_size // 2,
        ] = [
            255,
            0,
            0,
        ]  # Blue in BGR
        depth_image[
            cube_y - cube_size // 2: cube_y + cube_size // 2,
            cube_x - cube_size // 2: cube_x + cube_size // 2,
        ] = 800  # Closer depth

        return color_image, depth_image

    def detect_cube(self, color_image, depth_image):
        """
        Detect a blue cube in the image and return its position.

        Args:
            color_image (numpy.ndarray): BGR color image.
            depth_image (numpy.ndarray): Depth image (usually uint16).

        Returns:
            tuple or None: (x, y, depth) coordinates of cube center in pixels/meters,
                        or None if not found.
        """
        if color_image is None or depth_image is None:
            return None

        try:
            # Convert color image to HSV
            hsv_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

            # Create mask for blue color
            mask = cv2.inRange(hsv_image, self.lower_bound, self.upper_bound)

            # Apply morphological operations to clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Find contours
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                # Find the largest contour (assuming it's the cube)
                largest_contour = max(contours, key=cv2.contourArea)

                # Filter by area to avoid small noise
                if cv2.contourArea(largest_contour) > 500:
                    # Get bounding rectangle
                    x, y, w, h = cv2.boundingRect(largest_contour)

                    # Calculate centroid
                    cx = x + w // 2
                    cy = y + h // 2

                    # Get depth at centroid (convert to meters)
                    depth = (depth_image[cy, cx] *
                             0.001 if not self.use_simulation else 0.8)

                    return (cx, cy, depth)

            return None
        except Exception as e:
            print(f"Error in cube detection: {e}")
            return None

    def visualize_detection(self, color_image, cube_position):
        """
        Visualize the cube detection on the image.

        Args:
            color_image: BGR color image
            cube_position: (x, y, depth) tuple or None

        Returns:
            image: Image with detection visualization
        """
        if cube_position:
            cx, cy, depth = cube_position
            # Draw circle at cube center
            cv2.circle(color_image, (cx, cy), 15, (0, 0, 255), 3)
            # Draw rectangle around cube
            cv2.rectangle(color_image, (cx - 40, cy - 40),
                          (cx + 40, cy + 40), (0, 255, 0), 2)
            # Draw depth text
            cv2.putText(
                color_image,
                f"Depth: {depth:.2f}m",
                (cx - 50, cy - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                color_image,
                f"Position: ({cx}, {cy})",
                (cx - 60, cy - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        return color_image

    def __del__(self):
        """Clean up the RealSense pipeline."""
        if hasattr(
                self,
                "pipeline") and self.pipeline and not self.use_simulation:
            try:
                self.pipeline.stop()
            except BaseException:
                pass
