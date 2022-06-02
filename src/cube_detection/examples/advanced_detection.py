import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

from src.cube_detection.cube_detector import CubeDetector

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))


class AdvancedCubeDetector:
    def __init__(self):
        self.detector = CubeDetector()

    def run(self):
        print("Starting advanced cube detection. Press 'q' to quit.")

        try:
            while True:
                # Capture frame
                color_image, depth_image = self.detector.capture_frame()

                if color_image is None or depth_image is None:
                    print("Failed to capture frame")
                    continue

                # Detect cube
                cube_position = self.detector.detect_cube(
                    color_image, depth_image)

                # Visualize detection
                color_image = self.detector.visualize_detection(
                    color_image, cube_position
                )

                # Display additional information
                if cube_position:
                    cx, cy, depth = cube_position
                    info_text = f"Position: ({cx}, {cy}), Depth: {depth:.3f}m"
                    cv2.putText(
                        color_image,
                        info_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                # Display the image
                cv2.imshow("Advanced Cube Detection", color_image)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("Interrupted by user")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            cv2.destroyAllWindows()


def main():
    detector = AdvancedCubeDetector()
    detector.run()


if __name__ == "__main__":
    main()
