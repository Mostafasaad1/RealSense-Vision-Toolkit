import cv2
import numpy as np

def resize_image(image, width, height):
    """
    Resize an image to the specified dimensions.
    
    Args:
        image: Input image
        width: Target width
        height: Target height
        
    Returns:
        resized_image: Resized image
    """
    if image is None:
        return None
    return cv2.resize(image, (width, height))

def convert_to_grayscale(image):
    """
    Convert an image to grayscale.
    
    Args:
        image: Input image
        
    Returns:
        grayscale_image: Grayscale version of the input image
    """
    if image is None:
        return None
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def apply_gaussian_blur(image, kernel_size=5):
    """
    Apply Gaussian blur to an image.
    
    Args:
        image: Input image
        kernel_size: Size of the Gaussian kernel (should be odd)
        
    Returns:
        blurred_image: Blurred image
    """
    if image is None:
        return None
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure kernel size is odd
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

def adjust_brightness_contrast(image, brightness=0, contrast=1):
    """
    Adjust brightness and contrast of an image.
    
    Args:
        image: Input image
        brightness: Brightness adjustment (-100 to 100)
        contrast: Contrast adjustment (0 to 3)
        
    Returns:
        adjusted_image: Image with adjusted brightness and contrast
    """
    if image is None:
        return None
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
