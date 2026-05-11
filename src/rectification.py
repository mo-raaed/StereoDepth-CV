import cv2
import numpy as np
import matplotlib.pyplot as plt

def rectify_and_compute_disparity(mtx, dist, img_shape, baseline_mm, left_path, right_path, show_visualizations=False):
    # Hardcoded parallel camera configuration
    R = np.eye(3)
    T = np.array([[-baseline_mm], [0.0], [0.0]])

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(mtx, dist, mtx, dist, img_shape, R, T, alpha=0)
    print('Q matrix (disparity-to-depth):')
    print(np.round(Q, 4))

    map1_l, map2_l = cv2.initUndistortRectifyMap(mtx, dist, R1, P1, img_shape, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(mtx, dist, R2, P2, img_shape, cv2.CV_32FC1)
    
    imgL = cv2.imread(left_path)
    imgR = cv2.imread(right_path)
    
    if imgL is None or imgR is None:
        return None, None, None
        
    rectL = cv2.remap(imgL, map1_l, map2_l, cv2.INTER_LINEAR)
    rectR = cv2.remap(imgR, map1_r, map2_r, cv2.INTER_LINEAR)
    
    if show_visualizations:
        plt.figure(figsize=(15, 7))
        plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(rectL, cv2.COLOR_BGR2RGB)); plt.title('Rectified Left')
        for i in range(0, rectL.shape[0], 50): plt.axhline(i, color='r', alpha=0.3)
        plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(rectR, cv2.COLOR_BGR2RGB)); plt.title('Rectified Right')
        for i in range(0, rectR.shape[0], 50): plt.axhline(i, color='r', alpha=0.3)
        plt.show()

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
    
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=1040,
        blockSize=11,
        P1=8 * 3 * 9**2,
        P2=32 * 3 * 9**2,
        disp12MaxDiff=50,
        uniquenessRatio=10,
        speckleWindowSize=2000,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    
    disparity = stereo.compute(grayL, grayR)
    disp_float = disparity.astype(np.float32) / 16.0
    
    if show_visualizations:
        plt.figure(figsize=(10, 8))
        plt.imshow(disp_float, cmap='plasma')
        plt.colorbar(label='Disparity (pixels)')
        plt.title('SGBM Disparity Map')
        plt.show()

    return rectL, rectR, disp_float
