import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.aruco_detection.aruco_detector import ArucoDetector

def main():
    # Initialize ArUco detector
    detector = ArucoDetector()
    
    # Open camera (use 0 for default camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Starting ArUco detection. Press 'q' to quit.")
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
                
            # Detect markers
            corners, ids, rejected = detector.detect_markers(frame)
            
            # Visualize markers
            frame = detector.visualize_markers(frame, corners, ids)
            
            # Display frame
            cv2.imshow('ArUco Detection', frame)
            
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
