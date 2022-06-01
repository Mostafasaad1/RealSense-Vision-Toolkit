import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def load_test_images():
    """Load test images for feature matching."""
    # For demo, create synthetic images
    img1 = np.zeros((480, 640, 3), dtype=np.uint8)
    img2 = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw some shapes for feature detection
    cv2.rectangle(img1, (100, 100), (200, 200), (255, 255, 255), -1)
    cv2.circle(img2, (300, 200), 50, (255, 255, 255), -1)
    
    return cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

def main():
    # Load images (in practice, you would load real stereo images)
    img1, img2 = load_test_images()
    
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
    
    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)
    
    # Draw matches (top 50)
    matched_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None, 
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    # Display the matched image
    cv2.imshow('Feature Matching', matched_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
