import cv2
import numpy as np
import pyrealsense2 as rs
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.cube_detection.cube_detector import CubeDetector
from src.aruco_detection.aruco_detector import ArucoDetector

def main():
    """Demo application showing multiple computer vision capabilities."""
    print("Starting RealSense Vision Toolkit Demo...")
    print("Press '1' for cube detection, '2' for ArUco detection, 'q' to quit")
    
    # Initialize detectors
    cube_detector = CubeDetector()
    aruco_detector = ArucoDetector()
    
    # Camera calibration parameters for ArUco (demo values)
    camera_matrix = np.array([[640, 0, 320],
                             [0, 640, 240],
                             [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.array([0, 0, 0, 0, 0], dtype=np.float32)
    
    mode = 'cube'  # Default mode
    
    try:
        while True:
            # Capture frame
            color_image, depth_image = cube_detector.capture_frame()
            
            if color_image is None:
                print("Failed to capture frame")
                continue
            
            # Process based on mode
            if mode == 'cube' and depth_image is not None:
                # Cube detection mode
                cube_position = cube_detector.detect_cube(color_image, depth_image)
                color_image = cube_detector.visualize_detection(color_image, cube_position)
                cv2.putText(color_image, "Cube Detection Mode", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
            elif mode == 'aruco':
                # ArUco detection mode
                corners, ids, rejected = aruco_detector.detect_markers(color_image)
                color_image = aruco_detector.visualize_markers(
                    color_image, corners, ids, camera_matrix, dist_coeffs
                )
                cv2.putText(color_image, "ArUco Detection Mode", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display instructions
            cv2.putText(color_image, "Press '1' for Cube, '2' for ArUco, 'q' to quit", 
                       (10, color_image.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display the image
            cv2.imshow('RealSense Vision Toolkit Demo', color_image)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                mode = 'cube'
                print("Switched to cube detection mode")
            elif key == ord('2'):
                mode = 'aruco'
                print("Switched to ArUco detection mode")
                
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Error in demo: {e}")
    finally:
        cv2.destroyAllWindows()
        print("Demo terminated")

if __name__ == "__main__":
    main()
