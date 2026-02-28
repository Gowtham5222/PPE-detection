#!/usr/bin/env python
"""
YOLO Training Command Line Wrapper
Usage: python yolo_train.py detect train data=ppe.yaml model=yolov8n.pt epochs=80 imgsz=640 batch=16
"""
import os
import sys
import argparse

# Set environment variables to help with Windows multiprocessing
os.environ['YOLO_VERBOSE'] = 'False'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

# Monkey-patch ThreadPool to avoid Windows multiprocessing permission errors
from multiprocessing.pool import ThreadPool

class DummyPool:
    """Dummy pool that does nothing - used to bypass Windows multiprocessing issues"""
    def __init__(self, *args, **kwargs):
        pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        return False
    
    def map(self, func, iterable):
        """Sequential map instead of parallel"""
        return [func(item) for item in iterable]
    
    def imap(self, func, iterable):
        """Sequential imap instead of parallel"""
        return (func(item) for item in iterable)
    
    def starmap(self, func, iterable):
        """Sequential starmap instead of parallel"""
        return [func(*item) for item in iterable]

# Replace ThreadPool with DummyPool
import ultralytics.data.dataset as dataset_module
dataset_module.ThreadPool = DummyPool

from ultralytics import YOLO

def parse_args():
    """Parse command line arguments in the format: task mode key=value key=value..."""
    if len(sys.argv) < 3:
        print("Usage: python yolo_train.py detect train data=ppe.yaml model=yolov8n.pt epochs=80 imgsz=640 batch=16")
        sys.exit(1)
    
    # Parse key=value pairs
    params = {}
    for arg in sys.argv[3:]:
        if '=' in arg:
            key, value = arg.split('=', 1)
            # Try to convert to appropriate type
            try:
                if value.lower() in ('true', 'false'):
                    params[key] = value.lower() == 'true'
                elif '.' in value:
                    params[key] = float(value)
                else:
                    params[key] = int(value)
            except ValueError:
                params[key] = value
        else:
            params[arg] = True
    
    return params

if __name__ == '__main__':
    params = parse_args()
    
    # Get model file (default to yolov8n.pt if not specified)
    model_file = params.pop('model', 'yolov8n.pt')
    
    # Load model
    model = YOLO(model_file)
    
    # Set workers=0 for Windows compatibility
    if 'workers' not in params:
        params['workers'] = 0
    
    # Train the model
    print(f"Training with parameters: {params}")
    model.train(**params)
