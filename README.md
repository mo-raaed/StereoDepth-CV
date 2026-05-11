# Stereo Vision Depth Estimation

This repository contains a full pipeline for stereo vision-based depth estimation.

## Features
- Monocular camera calibration using a checkerboard
- Stereo rectification and disparity map computation using OpenCV's StereoSGBM
- Interactive point selection for semi-automated depth estimation
- Template matching for automatic right-image correspondence finding
- Accuracy evaluation against ground-truth measurements

## Directory Structure
- `src/`: Source code
  - `config.py`: Configuration parameters
  - `calibration.py`: Camera calibration module
  - `rectification.py`: Stereo image rectification and disparity map module
  - `depth_estimation.py`: Interactive depth calculation module
- `data/`: Images for calibration and objects (ignored in git)
- `main.py`: Entrypoint for the pipeline

## Usage
1. Install dependencies: 
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main script: 
   ```bash
   python main.py
   ```
