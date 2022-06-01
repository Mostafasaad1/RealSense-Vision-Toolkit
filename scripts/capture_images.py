import cv2
import numpy as np
import pyrealsense2 as rs
import os
import time

def main():
    """Capture images from RealSense camera for calibration."""
    # Create output directory
    output_dir = "calibration_images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Initialize RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        # Start streaming
        profile = pipeline.start(config)
        print("Starting image capture. Press 'c' to capture image, 'q' to quit.")
        print(f"Images will be saved to: {output_dir}")
        
        image_count = 0
        
        while True:
            # Wait for frames
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
                
            # Convert to numpy array
            color_image = np.asanyarray(color_frame.get_data())
            
            # Display the image
            cv2.imshow('Image Capture (Press c to capture, q to quit)', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                # Save image
                filename = os.path.join(output_dir, f"calibration_{image_count:03d}.jpg")
                cv2.imwrite(filename, color_image)
                print(f"Saved image: {filename}")
                image_count += 1
            elif key == ord('q'):
                break
                
    except Exception as e:
        print(f"Error: {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"Capture complete. Saved {image_count} images.")

if __name__ == "__main__":
    main()
