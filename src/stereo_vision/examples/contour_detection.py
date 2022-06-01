import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def create_test_image():
    """Create a test image with shapes for contour detection."""
    # Create a blank image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw some shapes
    cv2.rectangle(img, (50, 50), (200, 150), (255, 255, 255), -1)
    cv2.circle(img, (400, 100), 50, (255, 255, 255), -1)
    cv2.ellipse(img, (300, 300), (100, 50), 45, 0, 360, (255, 255, 255), -1)
    
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def main():
    # Load image (in practice, you would load a real image)
    img = create_test_image()
    
    if img is None:
        print("Error: Could not load image")
        return
    
    # Threshold the image
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours on original image
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(img_color, contours, -1, (0, 255, 0), 3)
    
    # Display the image with contours
    cv2.imshow('Contour Detection', img_color)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
