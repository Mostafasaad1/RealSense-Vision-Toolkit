import cv2
import numpy as np
import pyrealsense2 as rs
from ..utils.image_utils import convert_to_grayscale

class CubeDetector:
    def __init__(self, lower_bound=(100, 150, 0), upper_bound=(140, 255, 255)):
        """
        Initialize the CubeDetector with color thresholds.
        
        Args:
            lower_bound: Lower HSV threshold for color detection
            upper_bound: Upper HSV threshold for color detection
        """
        self.lower_bound = np.array(lower_bound, dtype=np.uint8)
        self.upper_bound = np.array(upper_bound, dtype=np.uint8)
        
        # Initialize RealSense pipeline
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Configure streams
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        
        # Start streaming
        try:
            self.pipeline.start(self.config)
        except Exception as e:
            print(f"Warning: Could not start RealSense camera: {e}")
            self.pipeline = None

    def capture_frame(self):
        """
        Capture a frame from the RealSense camera.
        
        Returns:
            tuple: (color_image, depth_image) or (None, None) if failed
        """
        if not self.pipeline:
            return None, None
            
        try:
            # Wait for a coherent pair of frames
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                return None, None
                
            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            return color_image, depth_image
        except Exception as e:
            print(f"Error capturing frame: {e}")
            return None, None

    def detect_cube(self, color_image, depth_image):
        """
        Detect a blue cube in the image and return its position.
        
        Args:
            color_image: BGR color image
            depth_image: Depth image
            
        Returns:
            tuple: (x, y, depth) coordinates of cube center, or None if not found
        """
        if color_image is None or depth_image is None:
            return None
            
        try:
            # Convert color image to HSV
            hsv_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
            
            # Create mask for blue color
            mask = cv2.inRange(hsv_image, self.lower_bound, self.upper_bound)
            
            # Apply morphological operations to clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find the largest contour (assuming it's the cube)
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Filter by area to avoid small noise
                if cv2.contourArea(largest_contour) > 500:
                    # Get bounding rectangle
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    
                    # Calculate centroid
                    cx = x + w // 2
                    cy = y + h // 2
                    
                    # Get depth at centroid
                    depth = depth_image[cy, cx] * 0.001  # Convert to meters
                    
                    return (cx, cy, depth)
                    
            return None
        except Exception as e:
            print(f"Error in cube detection: {e}")
            return None

    def visualize_detection(self, color_image, cube_position):
        """
        Visualize the cube detection on the image.
        
        Args:
            color_image: BGR color image
            cube_position: (x, y, depth) tuple or None
            
        Returns:
            image: Image with detection visualization
        """
        if cube_position:
            cx, cy, depth = cube_position
            # Draw circle at cube center
            cv2.circle(color_image, (cx, cy), 10, (0, 0, 255), 2)
            # Draw depth text
            cv2.putText(color_image, f"Depth: {depth:.2f}m", 
                       (cx - 50, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 0), 2)
        return color_image

    def __del__(self):
        """Clean up the RealSense pipeline."""
        if hasattr(self, 'pipeline') and self.pipeline:
            try:
                self.pipeline.stop()
            except:
                pass
