import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def main():
    # Initialize ArUco detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    
    # Create a simple grid board (5x7 markers)
    board = cv2.aruco.GridBoard((5, 7), 0.04, 0.01, aruco_dict)
    
    # Camera calibration parameters (placeholder values)
    camera_matrix = np.array([[640, 0, 320],
                             [0, 640, 240],
                             [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.array([0, 0, 0, 0, 0], dtype=np.float32)
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Starting ArUco board detection. Press 'q' to quit.")
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
                
            # Detect ArUco markers
            corners, ids, rejected = cv2.aruco.detectMarkers(
                frame, aruco_dict, parameters=parameters
            )
            
            if ids is not None and len(ids) > 0:
                # Estimate pose of the board
                try:
                    ret_val, rvec, tvec = cv2.aruco.estimatePoseBoard(
                        corners, ids, board, camera_matrix, dist_coeffs
                    )
                    
                    if ret_val:
                        # Draw axes for the board
                        cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, 0.1)
                except:
                    pass
            
            # Draw detected markers
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            
            # Display frame
            cv2.imshow('ArUco Board Detection', frame)
            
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
