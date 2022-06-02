import os
import sys

import pytest

from robot_controller import RobotController

# Add src to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_robot_controller_initialization():
    """Test RobotController initialization."""
    controller = RobotController()
    assert controller is not None
    assert hasattr(controller, 'update_interval')
    assert hasattr(controller, 'target_position')
    assert controller.target_position is None


def test_update_target_position():
    """Test updating target position."""
    controller = RobotController()
    test_position = (100, 200, 0.5)
    controller.update_target_position(test_position)
    assert controller.target_position == test_position


def test_robot_connection_status():
    """Test robot connection status."""
    controller = RobotController()
    # Should return boolean
    status = controller.is_connected()
    assert isinstance(status, bool)
