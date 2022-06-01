#!/bin/bash
echo "Running Pylint..."
python3 -m pylint .
echo "Running MyPy..."
python3 -m mypy .
#echo "Running pytest..."
python3 -m pytest -r A --verbosity=5 -v --cov=src --cov=main --cov=config --cov-report=term-missing
echo "Code checking complete!"
