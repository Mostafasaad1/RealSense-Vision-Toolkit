import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.aruco_detection.aruco_detector import ArucoDetector

def main():
    # Initialize ArUco detector
    detector = ArucoDetector()
    
    # Camera calibration parameters (these should be calibrated for your camera)
    # For demo purposes, using approximate values
    camera_matrix = np.array([[640, 0, 320],
                             [0, 640, 240],
                             [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.array([0, 0, 0, 0, 0], dtype=np.float32)
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Starting ArUco pose estimation. Press 'q' to quit.")
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
                
            # Detect markers
            corners, ids, rejected = detector.detect_markers(frame)
            
            # Visualize markers with pose
            frame = detector.visualize_markers(frame, corners, ids, camera_matrix, dist_coeffs)
            
            # Display frame
            cv2.imshow('ArUco Pose Estimation', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
