from collections import deque

import cv2
import numpy as np


class FilteredArucoDetector:
    def __init__(
            self,
            aruco_dict_name="DICT_4X4_50",
            marker_size=0.05,
            buffer_size=10):
        """
        Initialize the FilteredArucoDetector with temporal filtering.

        Args:
            aruco_dict_name: Name of the ArUco dictionary to use
            marker_size: Size of the markers in meters
            buffer_size: Size of the buffer for temporal filtering
        """
        from .aruco_detector import ArucoDetector

        self.detector = ArucoDetector(aruco_dict_name, marker_size)
        self.buffer_size = buffer_size
        self.pose_buffers = {}  # Store pose history for each marker ID

    def detect_markers(self, image):
        """Detect ArUco markers in the image."""
        return self.detector.detect_markers(image)

    def apply_temporal_filter(self, ids, tvecs, rvecs):
        """
        Apply temporal filtering to smooth pose estimates.

        Args:
            ids: Marker IDs
            tvecs: Translation vectors
            rvecs: Rotation vectors

        Returns:
            tuple: (filtered_tvecs, filtered_rvecs)
        """
        if ids is None or tvecs is None or rvecs is None:
            return tvecs, rvecs

        filtered_tvecs = []
        filtered_rvecs = []

        for i, marker_id in enumerate(ids.flatten()):
            # Initialize buffer for new marker
            if marker_id not in self.pose_buffers:
                self.pose_buffers[marker_id] = {
                    "tvecs": deque(maxlen=self.buffer_size),
                    "rvecs": deque(maxlen=self.buffer_size),
                }

            # Add current pose to buffer
            self.pose_buffers[marker_id]["tvecs"].append(tvecs[i])
            self.pose_buffers[marker_id]["rvecs"].append(rvecs[i])

            # Calculate average pose from buffer
            avg_tvec = np.mean(
                list(
                    self.pose_buffers[marker_id]["tvecs"]),
                axis=0)
            avg_rvec = np.mean(
                list(
                    self.pose_buffers[marker_id]["rvecs"]),
                axis=0)

            filtered_tvecs.append(avg_tvec)
            filtered_rvecs.append(avg_rvec)

        return np.array(filtered_tvecs), np.array(filtered_rvecs)

    def estimate_filtered_pose(self, corners, ids, camera_matrix, dist_coeffs):
        """
        Estimate pose with temporal filtering.

        Args:
            corners: Marker corners
            ids: Marker IDs
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients

        Returns:
            tuple: (filtered_rvecs, filtered_tvecs)
        """
        if corners is None or ids is None:
            return None, None

        rvecs, tvecs = self.detector.estimate_pose(
            corners, camera_matrix, dist_coeffs)

        if rvecs is not None and tvecs is not None:
            filtered_tvecs, filtered_rvecs = self.apply_temporal_filter(
                ids, tvecs, rvecs
            )
            return filtered_rvecs, filtered_tvecs

        return rvecs, tvecs

    def visualize_filtered_markers(
        self, image, corners, ids, camera_matrix, dist_coeffs
    ):
        """
        Visualize filtered markers on the image.

        Args:
            image: Input image
            corners: Marker corners
            ids: Marker IDs
            camera_matrix: Camera matrix
            dist_coeffs: Distortion coefficients

        Returns:
            image: Image with visualized markers
        """
        if image is None or ids is None:
            return image

        # Draw detected markers
        cv2.aruco.drawDetectedMarkers(image, corners, ids)

        # Estimate and draw filtered poses
        rvecs, tvecs = self.estimate_filtered_pose(
            corners, ids, camera_matrix, dist_coeffs
        )

        if rvecs is not None and tvecs is not None:
            for i in range(len(rvecs)):
                cv2.drawFrameAxes(
                    image, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], 0.1
                )
        return image
