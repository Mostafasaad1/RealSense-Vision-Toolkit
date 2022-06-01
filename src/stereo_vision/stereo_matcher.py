import cv2
import numpy as np

class StereoMatcher:
    def __init__(self, num_disparities=16, block_size=15):
        """
        Initialize the StereoMatcher.
        
        Args:
            num_disparities: Number of disparities (must be divisible by 16)
            block_size: Size of the block window
        """
        # Create StereoBM matcher
        self.stereo = cv2.StereoBM_create(
            numDisparities=num_disparities, 
            blockSize=block_size
        )
        
        # Set prefilter parameters
        self.stereo.setPreFilterType(cv2.STEREO_BM_PREFILTER_NORMALIZED_RESPONSE)
        self.stereo.setPreFilterSize(9)
        self.stereo.setPreFilterCap(31)
        self.stereo.setTextureThreshold(10)
        self.stereo.setUniquenessRatio(15)
        self.stereo.setSpeckleWindowSize(100)
        self.stereo.setSpeckleRange(32)

    def compute_disparity(self, left_image, right_image):
        """
        Compute disparity map from stereo images.
        
        Args:
            left_image: Left image (grayscale)
            right_image: Right image (grayscale)
            
        Returns:
            disparity: Disparity map or None if failed
        """
        if left_image is None or right_image is None:
            return None
            
        try:
            # Convert to grayscale if needed
            if len(left_image.shape) == 3:
                left_gray = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
            else:
                left_gray = left_image
                
            if len(right_image.shape) == 3:
                right_gray = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
            else:
                right_gray = right_image
            
            # Compute disparity
            disparity = self.stereo.compute(left_gray, right_gray)
            
            # Normalize for visualization
            disparity_normalized = cv2.normalize(
                disparity, None, alpha=0, beta=255, 
                norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
            
            return disparity_normalized
        except Exception as e:
            print(f"Error computing disparity: {e}")
            return None

    def visualize_disparity(self, disparity_map):
        """
        Visualize disparity map with colormap.
        
        Args:
            disparity_map: Disparity map
            
        Returns:
            colored_disparity: Colored disparity visualization
        """
        if disparity_map is None:
            return None
            
        try:
            # Apply colormap for better visualization
            colored_disparity = cv2.applyColorMap(disparity_map, cv2.COLORMAP_JET)
            return colored_disparity
        except Exception as e:
            print(f"Error visualizing disparity: {e}")
            return disparity_map
