import os
import sys

import cv2
import numpy as np

from src.aruco_detection.aruco_detector import ArucoDetector
from src.cube_detection.cube_detector import CubeDetector
from src.stereo_vision.stereo_matcher import StereoMatcher

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))


def create_demo_scene(mode="cube"):
    """Create a demo scene based on the mode."""
    if mode == "cube":
        # Create scene with blue cube
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = [30, 30, 30]  # Dark background

        # Add blue cube
        cv2.rectangle(img, (250, 150), (350, 250), (255, 0, 0), -1)
        cv2.rectangle(img, (250, 150), (350, 250), (200, 200, 200), 2)

        # Add some other objects
        cv2.circle(img, (150, 200), 30, (0, 0, 255), -1)  # Red circle
        cv2.circle(img, (450, 200), 25, (0, 255, 0), -1)  # Green circle

        return img, np.full((480, 640), 800, dtype=np.uint16)

    elif mode == "aruco":
        # Create scene with ArUco markers
        detector = ArucoDetector()
        img = detector.create_sample_markers((480, 640))
        return img, None

    elif mode == "stereo":
        # Create stereo pair
        img_left = np.zeros((480, 640, 3), dtype=np.uint8)
        img_right = np.zeros((480, 640, 3), dtype=np.uint8)

        # Draw background
        for i in range(0, 640, 40):
            cv2.line(img_left, (i, 0), (i, 480), (50, 50, 50), 1)
            cv2.line(img_right, (i, 0), (i, 480), (50, 50, 50), 1)

        # Add objects with disparity
        objects = [(200, 150), (400, 200), (300, 300)]
        for x, y in objects:
            cv2.circle(img_left, (x, y), 20, (0, 255, 0), -1)
            cv2.circle(img_right, (x - 15, y), 20,
                       (0, 255, 0), -1)  # 15px disparity

        return (img_left, img_right), None


def main():
    """Enhanced demo application."""
    print("Starting RealSense Vision Toolkit Demo...")
    print(
        "Press '1' for cube detection, '2' for ArUco detection, '3' for stereo vision"
    )
    print("Press 'q' to quit")

    # Initialize detectors
    cube_detector = CubeDetector()
    aruco_detector = ArucoDetector()
    stereo_matcher = StereoMatcher()

    # Camera calibration parameters for ArUco (demo values)
    camera_matrix = np.array(
        [[640, 0, 320], [0, 640, 240], [0, 0, 1]], dtype=np.float32
    )
    dist_coeffs = np.array([0, 0, 0, 0, 0], dtype=np.float32)

    mode = "cube"  # Default mode
    frame_count = 0

    try:
        while True:
            frame_count += 1

            # Create demo scene based on mode
            if mode == "cube":
                color_image, depth_image = create_demo_scene("cube")

                # Add some animation
                offset = int(20 * np.sin(frame_count * 0.1))
                if offset != 0:
                    # Move the cube slightly for animation effect
                    mask = (color_image == [255, 0, 0]).all(axis=2)
                    color_image[mask] = [30, 30, 30]  # Clear old position
                    cv2.rectangle(
                        color_image,
                        (250 + offset, 150),
                        (350 + offset, 250),
                        (255, 0, 0),
                        -1,
                    )
                    cv2.rectangle(
                        color_image,
                        (250 + offset, 150),
                        (350 + offset, 250),
                        (200, 200, 200),
                        2,
                    )

                # Cube detection
                cube_position = cube_detector.detect_cube(
                    color_image, depth_image)
                color_image = cube_detector.visualize_detection(
                    color_image, cube_position
                )
                cv2.putText(
                    color_image,
                    "Cube Detection Mode",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            elif mode == "aruco":
                color_image, _ = create_demo_scene("aruco")

                # ArUco detection
                corners, ids, rejected = aruco_detector.detect_markers(
                    color_image)
                color_image = aruco_detector.visualize_markers(
                    color_image, corners, ids, camera_matrix, dist_coeffs
                )
                cv2.putText(
                    color_image,
                    "ArUco Detection Mode",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            elif mode == "stereo":
                (img_left, img_right), _ = create_demo_scene("stereo")

                # Stereo matching
                disparity = stereo_matcher.compute_disparity(
                    img_left, img_right)
                if disparity is not None:
                    color_image = stereo_matcher.visualize_disparity(disparity)
                    # Add original left image on top
                    color_image = cv2.resize(color_image, (640, 240))
                    small_left = cv2.resize(img_left, (640, 240))
                    color_image = np.vstack([small_left, color_image])
                else:
                    color_image = img_left
                cv2.putText(
                    color_image,
                    "Stereo Vision Mode",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            # Display instructions
            instruction_text = "Press '1' Cube, '2' ArUco, '3' Stereo, 'q' Quit"
            cv2.putText(
                color_image,
                instruction_text,
                (10, color_image.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # Display the image
            cv2.imshow("RealSense Vision Toolkit Demo", color_image)

            # Handle key presses
            key = cv2.waitKey(50) & 0xFF  # 50ms delay for smoother animation
            if key == ord("q"):
                break
            elif key == ord("1"):
                mode = "cube"
                print("Switched to cube detection mode")
            elif key == ord("2"):
                mode = "aruco"
                print("Switched to ArUco detection mode")
            elif key == ord("3"):
                mode = "stereo"
                print("Switched to stereo vision mode")

    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Error in demo: {e}")
    finally:
        cv2.destroyAllWindows()
        print("Demo terminated")


if __name__ == "__main__":
    main()
