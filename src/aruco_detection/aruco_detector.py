import os
import sys

import cv2
import numpy as np

# Try relative imports first (for when running as module)
try:
    # from ...config.settings import DEFAULT_CAMERA_MATRIX, DEFAULT_DIST_COEFFS
    from config.settings import DEFAULT_CAMERA_MATRIX, DEFAULT_DIST_COEFFS
    RELATIVE_IMPORTS_WORK = True
except ImportError:
    # Fallback to absolute imports (for when running scripts directly)
    try:
        # Add parent directories to path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        sys.path.extend([parent_dir, grandparent_dir])

        from config.settings import DEFAULT_CAMERA_MATRIX, DEFAULT_DIST_COEFFS
    except ImportError:
        # Final fallback - use defaults
        DEFAULT_CAMERA_MATRIX = [[640, 0, 320], [0, 640, 240], [0, 0, 1]]
        DEFAULT_DIST_COEFFS = [0, 0, 0, 0, 0]


class ArucoDetector:
    def __init__(self, aruco_dict_name="DICT_4X4_50", marker_size=0.05):
        """
        Initialize the ArucoDetector.

        Args:
            aruco_dict_name: Name of the ArUco dictionary to use
            marker_size: Size of the markers in meters
        """
        # Get the ArUco dictionary
        try:
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(
                getattr(cv2.aruco, aruco_dict_name)
            )
        except AttributeError:
            print(
                f"Warning: Dictionary {aruco_dict_name} not found, using DICT_4X4_50")
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(
                cv2.aruco.DICT_4X4_50)

        self.marker_size = marker_size
        self.parameters = cv2.aruco.DetectorParameters()

        # Default camera parameters
        self.default_camera_matrix = np.array(
            DEFAULT_CAMERA_MATRIX, dtype=np.float32)
        self.default_dist_coeffs = np.array(
            DEFAULT_DIST_COEFFS, dtype=np.float32)

    def detect_markers(self, image):
        """
        Detect ArUco markers in the image.

        Args:
            image: Input image

        Returns:
            tuple: (corners, ids, rejected) or (None, None, None) if failed
        """
        if image is None:
            return None, None, None

        try:
            # Detect markers
            corners, ids, rejected = cv2.aruco.detectMarkers(
                image, self.aruco_dict, parameters=self.parameters
            )
            return corners, ids, rejected
        except Exception as e:
            print(f"Error detecting markers: {e}")
            return None, None, None

    def estimate_pose(self, corners, camera_matrix=None, dist_coeffs=None):
        """
        Estimate pose of detected markers.

        Args:
            corners: Marker corners from detectMarkers
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients

        Returns:
            tuple: (rvecs, tvecs) or (None, None) if failed
        """
        if corners is None or len(corners) == 0:
            return None, None

        # Use defaults if not provided
        if camera_matrix is None:
            camera_matrix = self.default_camera_matrix
        if dist_coeffs is None:
            dist_coeffs = self.default_dist_coeffs

        try:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, self.marker_size, camera_matrix, dist_coeffs
            )
            return rvecs, tvecs
        except Exception as e:
            print(f"Error estimating pose: {e}")
            return None, None

    def visualize_markers(
            self,
            image,
            corners,
            ids,
            camera_matrix=None,
            dist_coeffs=None):
        """
        Visualize detected markers on the image.

        Args:
            image: Input image
            corners: Marker corners
            ids: Marker IDs
            camera_matrix: Camera matrix for pose visualization
            dist_coeffs: Distortion coefficients for pose visualization

        Returns:
            image: Image with visualized markers
        """
        if image is None:
            return image

        # Use defaults if not provided
        if camera_matrix is None:
            camera_matrix = self.default_camera_matrix
        if dist_coeffs is None:
            dist_coeffs = self.default_dist_coeffs

        # Draw detected markers
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)

            # Draw axes if camera parameters are provided
            rvecs, tvecs = self.estimate_pose(
                corners, camera_matrix, dist_coeffs)
            if rvecs is not None and tvecs is not None:
                for i in range(len(rvecs)):
                    cv2.drawFrameAxes(image, camera_matrix, dist_coeffs,
                                      rvecs[i], tvecs[i], 0.1)
        return image

    def create_sample_markers(self, image_size=(480, 640)):
        """
        Create sample ArUco markers for testing.

        Args:
            image_size: Size of the output image

        Returns:
            image: Image with sample markers
        """
        # Create blank image
        image = np.zeros((image_size[0], image_size[1], 3), dtype=np.uint8)
        image[:] = 255  # White background

        # Create some sample markers
        marker_size = 80
        positions = [(100, 100), (300, 100), (100, 300), (300, 300)]

        for i, (x, y) in enumerate(positions):
            if i < 4:  # Create up to 4 markers
                # Create marker image
                marker_img = np.zeros(
                    (marker_size, marker_size), dtype=np.uint8)
                marker_img[:] = 255

                # Draw simple marker pattern (this is a simplified version)
                cv2.rectangle(
                    marker_img, (10, 10), (marker_size - 10, marker_size - 10), 0, 2)
                cv2.rectangle(
                    marker_img, (20, 20), (marker_size - 20, marker_size - 20), 0, 1)

                # Place marker on main image
                if y + \
                        marker_size <= image_size[0] and x + marker_size <= image_size[1]:
                    image[y:y + marker_size,
                          x:x + marker_size] = cv2.cvtColor(marker_img,
                                                            cv2.COLOR_GRAY2BGR)

                    # Add marker ID text
                    cv2.putText(image, f"ID: {i}", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return image
