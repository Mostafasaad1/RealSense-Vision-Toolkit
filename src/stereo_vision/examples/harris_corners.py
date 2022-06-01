import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def create_test_image():
    """Create a test image with corners for demonstration."""
    # Create a blank image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw some shapes that will have corners
    cv2.rectangle(img, (100, 100), (300, 200), (255, 255, 255), -1)
    cv2.rectangle(img, (350, 250), (500, 350), (255, 255, 255), -1)
    
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def main():
    # Load image (in practice, you would load a real image)
    img = create_test_image()
    
    if img is None:
        print("Error: Could not load image")
        return
    
    # Detect Harris corners
    # Convert to float32
    gray = np.float32(img)
    
    # Apply Harris corner detection
    dst = cv2.cornerHarris(gray, 2, 3, 0.04)
    
    # Result is dilated for marking the corners
    dst = cv2.dilate(dst, None)
    
    # Threshold for an optimal value, it may vary depending on the image
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img_color[dst > 0.01 * dst.max()] = [0, 0, 255]
    
    # Display the image with corners
    cv2.imshow('Harris Corners', img_color)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
