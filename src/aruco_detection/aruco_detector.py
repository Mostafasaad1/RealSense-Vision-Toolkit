import cv2
import numpy as np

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
            print(f"Warning: Dictionary {aruco_dict_name} not found, using DICT_4X4_50")
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            
        self.marker_size = marker_size
        self.parameters = cv2.aruco.DetectorParameters()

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

    def estimate_pose(self, corners, camera_matrix, dist_coeffs):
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
            
        try:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, self.marker_size, camera_matrix, dist_coeffs
            )
            return rvecs, tvecs
        except Exception as e:
            print(f"Error estimating pose: {e}")
            return None, None

    def visualize_markers(self, image, corners, ids, camera_matrix=None, dist_coeffs=None):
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
            
        # Draw detected markers
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            
            # Draw axes if camera parameters are provided
            if camera_matrix is not None and dist_coeffs is not None:
                rvecs, tvecs = self.estimate_pose(corners, camera_matrix, dist_coeffs)
                if rvecs is not None and tvecs is not None:
                    for i in range(len(rvecs)):
                        cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, 
                                        rvecs[i], tvecs[i], 0.1)
        return image
