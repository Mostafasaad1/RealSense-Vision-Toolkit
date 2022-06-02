import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))


def create_stereo_test_images():
    """Create realistic stereo test images for feature matching."""
    # Create two similar images with some offset
    height, width = 480, 640
    img1 = np.zeros((height, width, 3), dtype=np.uint8)
    img2 = np.zeros((height, width, 3), dtype=np.uint8)

    # Draw background pattern
    for i in range(0, width, 20):
        cv2.line(img1, (i, 0), (i, height), (50, 50, 50), 1)
        cv2.line(img2, (i, 0), (i, height), (50, 50, 50), 1)

    # Draw features that will be shifted between images (simulating stereo)
    features = [(150, 100), (300, 150), (450, 200),
                (200, 300), (400, 350), (100, 400)]

    for x, y in features:
        # Feature in left image
        cv2.circle(img1, (x, y), 15, (0, 255, 0), -1)
        cv2.circle(img1, (x, y), 20, (0, 100, 0), 2)

        # Same feature shifted in right image (simulating stereo disparity)
        disparity = 15  # pixels
        cv2.circle(img2, (x - disparity, y), 15, (0, 255, 0), -1)
        cv2.circle(img2, (x - disparity, y), 20, (0, 100, 0), 2)

    # Add some unique features to each image
    cv2.rectangle(img1, (500, 50), (550, 100), (255, 0, 0), -1)
    cv2.rectangle(img2, (50, 350), (100, 400), (0, 0, 255), -1)

    return cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(
        img2, cv2.COLOR_BGR2GRAY
    )


def main():
    # Create test stereo images
    img1, img2 = create_stereo_test_images()

    if img1 is None or img2 is None:
        print("Error: Could not create test images")
        return

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures=500)

    # Find keypoints and descriptors
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None:
        print("Error: Could not compute descriptors")
        return

    # Initialize BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Match descriptors
    matches = bf.match(des1, des2)

    if len(matches) == 0:
        print("No matches found")
        return

    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)

    print(f"Found {len(matches)} matches")

    # Draw matches (top 30)
    matched_img = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        matches[:30],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    # Add labels
    height, width = matched_img.shape[:2]
    cv2.putText(matched_img, "Left Image", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(
        matched_img,
        "Right Image",
        (width // 2 + 20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    # Display the matched image
    cv2.imshow("Stereo Feature Matching (Top 30 matches)", matched_img)
    print("Press any key to close the window")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
