import cv2
import numpy as np
import glob
import os

class CameraCalibrator:
    def __init__(self, chessboard_size=(9, 6), square_size=0.025):
        """
        Initialize the CameraCalibrator.
        
        Args:
            chessboard_size: Number of inner corners per chessboard (width, height)
            square_size: Size of a square in meters
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Prepare object points (0,0,0), (1,0,0), (2,0,0) ....,(8,5,0)
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size

    def calibrate_from_images(self, images_path):
        """
        Calibrate camera from chessboard images.
        
        Args:
            images_path: Path to directory containing calibration images
            
        Returns:
            tuple: (camera_matrix, dist_coeffs, rvecs, tvecs) or (None, None, None, None) if failed
        """
        # Arrays to store object points and image points
        objpoints = []  # 3d points in real world space
        imgpoints = []  # 2d points in image plane
        
        # Get list of images
        images = glob.glob(os.path.join(images_path, "*.jpg")) + \
                 glob.glob(os.path.join(images_path, "*.png"))
        
        if not images:
            print("No images found in the specified path")
            return None, None, None, None
            
        print(f"Found {len(images)} images for calibration")
        
        for fname in images:
            img = cv2.imread(fname)
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
            
            # If found, add object points, image points
            if ret:
                objpoints.append(self.objp)
                
                # Refine corner positions
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                imgpoints.append(corners2)
                
                # Draw and display corners
                cv2.drawChessboardCorners(img, self.chessboard_size, corners2, ret)
                # Uncomment the next line to see the detected corners
                # cv2.imshow('Calibration', img)
                # cv2.waitKey(500)
        
        cv2.destroyAllWindows()
        
        if len(objpoints) == 0:
            print("No valid chessboard patterns found")
            return None, None, None, None
            
        # Calibrate camera
        try:
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None
            )
            
            print(f"Calibration successful with {len(objpoints)} images")
            print(f"Reprojection error: {ret}")
            
            return camera_matrix, dist_coeffs, rvecs, tvecs
        except Exception as e:
            print(f"Calibration failed: {e}")
            return None, None, None, None

    def save_calibration(self, camera_matrix, dist_coeffs, filename):
        """
        Save calibration parameters to a file.
        
        Args:
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            filename: Output filename
        """
        np.savez(filename, 
                camera_matrix=camera_matrix, 
                dist_coeffs=dist_coeffs)
        print(f"Calibration saved to {filename}")

    def load_calibration(self, filename):
        """
        Load calibration parameters from a file.
        
        Args:
            filename: Input filename
            
        Returns:
            tuple: (camera_matrix, dist_coeffs) or (None, None) if failed
        """
        try:
            data = np.load(filename)
            camera_matrix = data['camera_matrix']
            dist_coeffs = data['dist_coeffs']
            print(f"Calibration loaded from {filename}")
            return camera_matrix, dist_coeffs
        except Exception as e:
            print(f"Failed to load calibration: {e}")
            return None, None

    def undistort_image(self, image, camera_matrix, dist_coeffs):
        """
        Undistort an image using calibration parameters.
        
        Args:
            image: Input image
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            
        Returns:
            image: Undistorted image
        """
        if image is None or camera_matrix is None or dist_coeffs is None:
            return image
            
        try:
            h, w = image.shape[:2]
            new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                camera_matrix, dist_coeffs, (w, h), 1, (w, h)
            )
            
            # Undistort
            undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)
            
            # Crop the image
            x, y, w, h = roi
            undistorted = undistorted[y:y+h, x:x+w]
            
            return undistorted
        except Exception as e:
            print(f"Error undistorting image: {e}")
            return image
