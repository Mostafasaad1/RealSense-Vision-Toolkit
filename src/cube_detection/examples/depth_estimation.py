import cv2
import numpy as np
import pyrealsense2 as rs
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.cube_detection.cube_detector import CubeDetector

def main():
    # Initialize cube detector
    detector = CubeDetector()
    
    print("Starting depth estimation. Press 'q' to quit.")
    
    try:
        while True:
            # Capture frame
            color_image, depth_image = detector.capture_frame()
            
            if color_image is None or depth_image is None:
                print("Failed to capture frame")
                continue
                
            # Detect cube
            cube_position = detector.detect_cube(color_image, depth_image)
            
            # Print depth information
            if cube_position:
                cx, cy, depth = cube_position
                print(f"Cube detected at ({cx}, {cy}) with depth {depth:.3f} meters")
            
            # Visualize detection
            color_image = detector.visualize_detection(color_image, cube_position)
            
            # Display the image
            cv2.imshow('Depth Estimation', color_image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
