import os

import cv2
import numpy as np


def create_calibration_board(
        output_path="calibration_board.png",
        chessboard_size=(
            9,
            6),
        square_size=100):
    """
    Create a chessboard pattern for camera calibration.

    Args:
        output_path: Path to save the image
        chessboard_size: Number of inner corners (width, height)
        square_size: Size of each square in pixels
    """
    # Calculate image size
    width = chessboard_size[0] * square_size + 2 * square_size
    height = chessboard_size[1] * square_size + 2 * square_size

    # Create white image
    img = np.ones((height, width), dtype=np.uint8) * 255

    # Draw chessboard
    for i in range(chessboard_size[1]):
        for j in range(chessboard_size[0]):
            # Draw black squares
            if (i + j) % 2 == 0:
                x1 = j * square_size + square_size
                y1 = i * square_size + square_size
                x2 = x1 + square_size
                y2 = y1 + square_size
                cv2.rectangle(img, (x1, y1), (x2, y2), 0, -1)

    # Save image
    cv2.imwrite(output_path, img)
    print(f"Calibration board saved to {output_path}")
    return img


def create_test_scene(output_path="test_scene.png"):
    """
    Create a test scene with various shapes for computer vision testing.

    Args:
        output_path: Path to save the image
    """
    # Create image
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    # Draw background
    img[:] = [30, 30, 30]  # Dark gray

    # Draw various shapes
    shapes = [
        # Blue rectangle (cube simulation)
        ("rectangle", (255, 0, 0), (100, 100, 80, 80)),
        # Red circle
        ("circle", (0, 0, 255), (300, 150, 40)),
        # Green triangle
        ("triangle", (0, 255, 0), [(400, 300), (450, 250), (500, 300)]),
        # Yellow ellipse
        ("ellipse", (0, 255, 255), (200, 350, 60, 30, 45)),
        # Purple polygon
        ("polygon", (255, 0, 255), [(500, 100),
         (550, 120), (530, 170), (480, 150)]),
    ]

    for shape_type, color, params in shapes:
        if shape_type == "rectangle":
            x, y, w, h = params
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        elif shape_type == "circle":
            x, y, r = params
            cv2.circle(img, (x, y), r, color, -1)
        elif shape_type == "triangle":
            points = np.array(params, np.int32)
            cv2.fillPoly(img, [points], color)
        elif shape_type == "ellipse":
            x, y, a, b, angle = params
            cv2.ellipse(img, (x, y), (a, b), angle, 0, 360, color, -1)
        elif shape_type == "polygon":
            points = np.array(params, np.int32)
            cv2.fillPoly(img, [points], color)

    # Add some noise
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    # Save image
    cv2.imwrite(output_path, img)
    print(f"Test scene saved to {output_path}")
    return img


def main():
    """Create all test data."""
    print("Creating test data...")

    # Create directories
    os.makedirs("test_data", exist_ok=True)

    # Create calibration board
    calibration_img = create_calibration_board(
        "test_data/calibration_board.png")

    # Create test scene
    test_img = create_test_scene("test_data/test_scene.png")

    # Show images
    cv2.imshow("Calibration Board", calibration_img)
    cv2.imshow("Test Scene", test_img)

    print("Test data created successfully!")
    print("Press any key to close windows")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
