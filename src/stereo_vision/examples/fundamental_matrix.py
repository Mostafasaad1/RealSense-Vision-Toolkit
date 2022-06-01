import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def create_test_images():
    """Create test stereo images for fundamental matrix computation."""
    # Create two similar images with some offset
    img1 = np.zeros((480, 640, 3), dtype=np.uint8)
    img2 = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw some features
    for i in range(10):
        x = np.random.randint(50, 590)
        y = np.random.randint(50, 430)
        cv2.circle(img1, (x, y), 5, (255, 255, 255), -1)
        # Add some displacement for the second image
        cv2.circle(img2, (x + np.random.randint(-10, 10), y + np.random.randint(-5, 5)), 5, (255, 255, 255), -1)
    
    return cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

def main():
    # Load images (in practice, you would load real stereo images)
    img1, img2 = create_test_images()
    
    if img1 is None or img2 is None:
        print("Error: Could not load images")
        return
    
    # Initialize ORB detector
    orb = cv2.ORB_create()
    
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
    
    if len(matches) < 8:
        print("Not enough matches for fundamental matrix computation")
        return
    
    # Extract matched keypoints
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Compute fundamental matrix
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.RANSAC, 4, 0.999)
    
    if F is None:
        print("Could not compute fundamental matrix")
        return
    
    print("Fundamental Matrix:")
    print(F)
    
    # Select inliers
    pts1_inliers = pts1[mask.ravel() == 1]
    pts2_inliers = pts2[mask.ravel() == 1]
    
    print(f"Number of inliers: {len(pts1_inliers)}")
    
    # For visualization, we'll just show the images side by side
    combined = np.hstack((img1, img2))
    cv2.imshow('Stereo Images', combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
