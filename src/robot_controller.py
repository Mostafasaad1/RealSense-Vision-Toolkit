import time
import numpy as np
import sys
import os

# Try relative imports first (for when running as module)
try:
    from ..config.settings import ROBOT_UPDATE_INTERVAL
    RELATIVE_IMPORTS_WORK = True
except ImportError:
    # Fallback to absolute imports (for when running scripts directly)
    try:
        # Add parent directories to path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        sys.path.extend([parent_dir, grandparent_dir])
        
        from config.settings import ROBOT_UPDATE_INTERVAL
    except ImportError:
        # Final fallback - use defaults
        ROBOT_UPDATE_INTERVAL = 0.1

class RobotController:
    def __init__(self, update_interval=None):
        """
        Initialize the RobotController.
        
        Args:
            update_interval: Time interval between robot updates in seconds
        """
        self.update_interval = update_interval or ROBOT_UPDATE_INTERVAL
        self.target_position = None
        self.last_update_time = 0
        self.robot = None
        
        # Try to import and initialize RoboDK
        try:
            from robodk.robolink import Robolink
            from robodk.robomath import Pose
            
            # Initialize RoboDK connection
            self.RDK = Robolink()
            self.robot = self.RDK.Item('', Robolink.ITEM_TYPE_ROBOT)
            
            if not self.robot.Valid():
                print("Warning: No robot found in RoboDK station")
                self.robot = None
            else:
                print("Robot controller initialized successfully")
                
        except ImportError:
            print("Warning: RoboDK not installed. Robot control will be simulated.")
            self.RDK = None
            self.robot = None
        except Exception as e:
            print(f"Warning: Could not initialize robot: {e}")
            self.RDK = None
            self.robot = None

    def update_target_position(self, position):
        """
        Update the target position.
        
        Args:
            position: Target position (x, y, depth) or (x, y) tuple
        """
        self.target_position = position

    def move_to_target(self):
        """
        Move the robot to the target position.
        """
        # Check if enough time has passed since last update
        current_time = time.time()
        if current_time - self.last_update_time < self.update_interval:
            return
            
        self.last_update_time = current_time
        
        if self.target_position is None:
            return
            
        try:
            if self.robot:
                # Real robot control using RoboDK
                self._move_real_robot()
            else:
                # Simulated robot control
                self._move_simulated_robot()
        except Exception as e:
            print(f"Error moving robot: {e}")

    def _move_real_robot(self):
        """Move the real robot to target position."""
        # Convert position to robot coordinates (this is a simplified example)
        x, y, z = self.target_position if len(self.target_position) == 3 else \
                 (self.target_position[0], self.target_position[1], 0)
                 
        # Convert pixel coordinates to world coordinates (simplified)
        world_x = x * 0.001  # Convert pixels to meters
        world_y = y * 0.001
        world_z = z if len(self.target_position) == 3 else 0
        
        # Create target pose (this would need to be adjusted for your specific robot setup)
        target_pose = self.robot.Pose()
        target_pose.setPos([world_x, world_y, world_z])
        
        # Move robot
        self.robot.MoveL(target_pose)
        print(f"Moved robot to position: ({world_x:.3f}, {world_y:.3f}, {world_z:.3f})")

    def _move_simulated_robot(self):
        """Simulate robot movement."""
        print(f"Simulated robot move to position: {self.target_position}")

    def is_connected(self):
        """
        Check if robot is connected.
        
        Returns:
            bool: True if robot is connected, False otherwise
        """
        return self.robot is not None and (self.RDK is None or self.robot.Valid())