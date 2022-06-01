import cv2
import numpy as np
import pyrealsense2 as rs
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def main():
    # Initialize RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Enable infrared stream
    config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
    
    try:
        # Start streaming
        profile = pipeline.start(config)
        print("Starting infrared capture. Press 'q' to quit.")
        
        while True:
            # Wait for frames
            frames = pipeline.wait_for_frames()
            ir_frame = frames.get_infrared_frame(1)
            
            if not ir_frame:
                continue
                
            # Convert to numpy array
            ir_image = np.asanyarray(ir_frame.get_data())
            
            # Display the infrared image
            cv2.imshow('Infrared Capture', ir_image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Error: {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
