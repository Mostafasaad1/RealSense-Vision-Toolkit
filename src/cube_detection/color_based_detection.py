import cv2
import numpy as np

class ColorBasedDetector:
    def __init__(self, lower_bound=(100, 150, 0), upper_bound=(140, 255, 255)):
        """
        Initialize the ColorBasedDetector with color thresholds.
        
        Args:
            lower_bound: Lower HSV threshold for color detection
            upper_bound: Upper HSV threshold for color detection
        """
        self.lower_bound = np.array(lower_bound, dtype=np.uint8)
        self.upper_bound = np.array(upper_bound, dtype=np.uint8)

    def detect_object(self, frame):
        """
        Detect an object based on color in the image.
        
        Args:
            frame: BGR color image
            
        Returns:
            tuple: (x, y) coordinates of object center, or None if not found
        """
        if frame is None:
            return None
            
        try:
            # Convert color image to HSV
            hsv_image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Create mask for specified color
            mask = cv2.inRange(hsv_image, self.lower_bound, self.upper_bound)
            
            # Apply morphological operations to clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find the largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Filter by area to avoid small noise
                if cv2.contourArea(largest_contour) > 500:
                    # Get bounding rectangle
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    
                    # Calculate centroid
                    cx = x + w // 2
                    cy = y + h // 2
                    
                    return (cx, cy)
                    
            return None
        except Exception as e:
            print(f"Error in color-based detection: {e}")
            return None

    def visualize_detection(self, frame, object_position):
        """
        Visualize the object detection on the image.
        
        Args:
            frame: BGR color image
            object_position: (x, y) tuple or None
            
        Returns:
            image: Image with detection visualization
        """
        if object_position:
            cx, cy = object_position
            # Draw circle at object center
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), 2)
        return frame
