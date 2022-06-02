import ast
import glob
import os
import sys

import pytest


def test_project_structure():
    """Test that the project has the expected directory structure."""
    base_path = os.path.join(os.path.dirname(__file__), '..')
    expected_dirs = [
        'src',
        'src/cube_detection',
        'src/aruco_detection',
        'src/calibration',
        'src/stereo_vision',
        'src/utils',
        'tests',
        'scripts',
        'config'
    ]

    for dir_path in expected_dirs:
        full_path = os.path.join(base_path, dir_path)
        assert os.path.exists(full_path), f"Directory {full_path} should exist"


def test_required_files():
    """Test that required files exist."""
    base_path = os.path.join(os.path.dirname(__file__), '..')
    required_files = [
        'README.md',
        'requirements.txt',
        'src/main.py',
        'src/robot_controller.py',
        'config/settings.py'
    ]

    for file_path in required_files:
        full_path = os.path.join(base_path, file_path)
        assert os.path.exists(full_path), f"File {full_path} should exist"


def test_python_syntax():
    """Test that Python files have valid syntax."""
    base_path = os.path.join(os.path.dirname(__file__), '..')

    # Find all Python files
    python_files = []
    for root, dirs, files in os.walk(os.path.join(base_path, 'src')):
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))

    for root, dirs, files in os.walk(os.path.join(base_path, 'tests')):
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))

    python_files.append(
        os.path.join(
            base_path,
            'scripts',
            'capture_images.py'))
    python_files.append(os.path.join(base_path, 'config', 'settings.py'))
    python_files.append(os.path.join(base_path, 'demo.py'))

    for file_path in python_files:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                try:
                    ast.parse(f.read())
                except SyntaxError as e:
                    pytest.fail(f"Syntax error in {file_path}: {e}")
