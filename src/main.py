import cv2
import time
import sys
import os
sys.path.append(os.path.dirname(__file__))

from cube_detection.cube_detector import CubeDetector
from robot_controller import RobotController

def main():
    """Main application loop."""
    print("Starting RealSense Vision Toolkit...")
    
    # Initialize components
    try:
        cube_detector = CubeDetector()
        robot_controller = RobotController()
        
        print("Components initialized successfully")
        print("Press 'q' to quit the application")
        
    except Exception as e:
        print(f"Error initializing components: {e}")
        return
    
    # Main loop
    try:
        while True:
            # Capture frame from RealSense camera
            color_frame, depth_frame = cube_detector.capture_frame()
            
            if color_frame is None or depth_frame is None:
                print("Warning: Failed to capture frame")
                time.sleep(0.1)
                continue
            
            # Detect cube
            cube_position = cube_detector.detect_cube(color_frame, depth_frame)
            
            if cube_position:
                # Update robot target position
                robot_controller.update_target_position(cube_position)
                
                # Move robot to target position
                robot_controller.move_to_target()
                
                print(f"Cube detected at: x={cube_position[0]}, y={cube_position[1]}, depth={cube_position[2]:.3f}m")
            
            # Visualize detection
            color_frame = cube_detector.visualize_detection(color_frame, cube_position)
            
            # Display frame
            cv2.imshow('RealSense Vision Toolkit', color_frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
    except Exception as e:
        print(f"Error in main loop: {e}")
    finally:
        # Cleanup
        cv2.destroyAllWindows()
        print("Application terminated")

if __name__ == "__main__":
    main()
