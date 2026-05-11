import sys
import os

# Add src to path so we can run main.py easily
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.calibration import calibrate_camera
from src.rectification import rectify_and_compute_disparity
from src.depth_estimation import interactive_depth_estimation
import pandas as pd

def main():
    print("=====================================")
    print(" Stereo Vision Depth Estimation      ")
    print("=====================================")
    
    # 1. Calibration
    print("\n[1/3] Camera Calibration")
    mtx, dist, img_shape, success_count = calibrate_camera(
        config.CALIB_DIR, 
        config.CHECKERBOARD_ROWS, 
        config.CHECKERBOARD_COLS, 
        config.SQUARE_SIZE_MM, 
        show_visualizations=True
    )
    
    if success_count == 0:
        print("Calibration failed. Exiting.")
        return
        
    # 2. Rectification & Disparity
    print("\n[2/3] Stereo Rectification & Disparity")
    rectL, rectR, disp = rectify_and_compute_disparity(
        mtx, dist, img_shape, 
        config.BASELINE_MM, 
        config.STEREO_LEFT_PATH, 
        config.STEREO_RIGHT_PATH, 
        show_visualizations=True
    )
    
    if rectL is None or rectR is None:
        print("Stereo images not found. Add them to data/object images/ directory. Exiting.")
        return
        
    # 3. Depth Estimation
    print("\n[3/3] Interactive Depth Estimation")
    df_results = interactive_depth_estimation(
        rectL, rectR, mtx, config.BASELINE_MM, config.GROUND_TRUTH
    )
    
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
