import pytest
import os
import sys

def test_project_structure():
    """Test that the project has the expected directory structure."""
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
        assert os.path.exists(dir_path), f"Directory {dir_path} should exist"

def test_required_files():
    """Test that required files exist."""
    required_files = [
        'README.md',
        'requirements.txt',
        'src/main.py',
        'src/robot_controller.py',
        'config/settings.py'
    ]
    
    for file_path in required_files:
        assert os.path.exists(file_path), f"File {file_path} should exist"

def test_python_syntax():
    """Test that Python files have valid syntax."""
    import ast
    import glob
    
    # Find all Python files
    python_files = glob.glob("src/**/*.py", recursive=True)
    python_files += glob.glob("tests/*.py")
    python_files += glob.glob("scripts/*.py")
    python_files += ["config/settings.py"]
    
    for file_path in python_files:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                try:
                    ast.parse(f.read())
                except SyntaxError as e:
                    pytest.fail(f"Syntax error in {file_path}: {e}")
