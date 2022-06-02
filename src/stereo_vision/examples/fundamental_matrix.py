import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))


def create_stereo_pair_with_known_correspondences():
    """Create stereo pair with known point correspondences."""
    # Create two images with known features
    height, width = 480, 640
    img1 = np.zeros((height, width, 3), dtype=np.uint8)
    img2 = np.zeros((height, width, 3), dtype=np.uint8)

    # Draw background
    img1[:] = [30, 30, 30]
    img2[:] = [30, 30, 30]

    # Define known 3D points and their projections
    # These represent points in 3D space projected to both camera views
    points_3d = np.array(
        [
            [0, 0, 1],  # Point 1
            [0.1, 0, 1],  # Point 2
            [0, 0.1, 1],  # Point 3
            [-0.1, 0, 1],  # Point 4
            [0, -0.1, 1],  # Point 5
            [0.05, 0.05, 1],  # Point 6
            [-0.05, 0.05, 1],  # Point 7
            [0.05, -0.05, 1],  # Point 8
            [-0.05, -0.05, 1],  # Point 9
        ],
        dtype=np.float32,
    )

    # Simple camera matrices (simulating two cameras with baseline)
    # Camera 1 (left)
    K1 = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float32)

    # Camera 2 (right) - shifted 0.1 meters to the right
    K2 = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float32)

    # Projection matrices
    # Camera 1 at origin
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])

    # Camera 2 translated 0.1m to the right
    t = np.array([[0.1, 0, 0]]).T
    P2 = np.hstack([np.eye(3), -t])

    # Project 3D points to image coordinates
    pts1_hom = (
        K1 @ P1 @ np.hstack([points_3d, np.ones((points_3d.shape[0], 1))]).T).T
    pts2_hom = (
        K1 @ P2 @ np.hstack([points_3d, np.ones((points_3d.shape[0], 1))]).T
    ).T  # Using K1 for simplicity

    # Convert to 2D points
    pts1 = (pts1_hom[:, :2] / pts1_hom[:, 2:3]).astype(np.float32)
    pts2 = (pts2_hom[:, :2] / pts2_hom[:, 2:3]).astype(np.float32)

    # Draw points on images
    for i, (p1, p2) in enumerate(zip(pts1, pts2)):
        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])

        if 0 <= x1 < width and 0 <= y1 < height:
            cv2.circle(img1, (x1, y1), 8, (0, 255, 0), -1)
            cv2.putText(
                img1,
                str(i + 1),
                (x1 + 10, y1 + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        if 0 <= x2 < width and 0 <= y2 < height:
            cv2.circle(img2, (x2, y2), 8, (0, 255, 0), -1)
            cv2.putText(
                img2,
                str(i + 1),
                (x2 + 10, y2 + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

    return img1, img2, pts1, pts2


def main():
    # Create stereo pair with known correspondences
    img1, img2, pts1, pts2 = create_stereo_pair_with_known_correspondences()

    if img1 is None or img2 is None:
        print("Error: Could not create stereo pair")
        return

    print(f"Created stereo pair with {len(pts1)} known correspondences")

    # Reshape points for fundamental matrix computation
    points1 = pts1.reshape(-1, 1, 2)
    points2 = pts2.reshape(-1, 1, 2)

    # Compute fundamental matrix using 8-point algorithm
    F, mask = cv2.findFundamentalMat(points1, points2, cv2.FM_8POINT)

    if F is None:
        print("Could not compute fundamental matrix")
        return

    print("Fundamental Matrix:")
    print(F)

    # Verify the fundamental matrix property: x2^T * F * x1 = 0
    print("\nVerification (should be close to 0):")
    for i in range(min(5, len(pts1))):  # Check first 5 points
        x1 = np.append(pts1[i], 1)  # Homogeneous coordinates
        x2 = np.append(pts2[i], 1)
        error = x2.T @ F @ x1
        print(f"Point {i+1}: {error:.6f}")

    # Create visualization
    combined = np.hstack((img1, img2))

    # Draw lines connecting corresponding points
    for i, (p1, p2) in enumerate(zip(pts1, pts2)):
        if i >= 10:  # Only draw first 10 connections for clarity
            break
        x1, y1 = int(p1[0]), int(p1[1])
        # Offset for right image
        x2, y2 = int(p2[0]) + img1.shape[1], int(p2[1])
        cv2.line(combined, (x1, y1), (x2, y2), (0, 100, 255), 1)

    # Add labels
    cv2.putText(combined, "Left Camera", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(
        combined,
        "Right Camera",
        (img1.shape[1] + 20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    # Display results
    cv2.imshow("Stereo Pair with Fundamental Matrix", combined)
    print("\nFundamental Matrix computed successfully!")
    print("Green dots show corresponding points")
    print("Orange lines connect corresponding points")
    print("Press any key to close")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
