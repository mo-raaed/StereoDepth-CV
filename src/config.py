import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

CALIB_DIR = os.path.join(DATA_DIR, 'calibration images', '*.jpg')
STEREO_LEFT_PATH = os.path.join(DATA_DIR, 'object images', 'left.jpg')
STEREO_RIGHT_PATH = os.path.join(DATA_DIR, 'object images', 'right.jpg')

# Camera parameters
BASELINE_MM = 130.0
CHECKERBOARD_ROWS = 6
CHECKERBOARD_COLS = 8
SQUARE_SIZE_MM = 24.3  # Update this with your printed square size

# Ground Truth Real Depth (in mm)
GROUND_TRUTH = {
    'water bottle': {'real_depth_mm': 455.0},
    'perfume': {'real_depth_mm': 620.0},
    'mouse': {'real_depth_mm': 720.0},
    'power bank': {'real_depth_mm': 900.0}
}
