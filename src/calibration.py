import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt

def calibrate_camera(calib_dir, rows, cols, square_size, show_visualizations=False):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:,:2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    objpoints = []
    imgpoints = []

    images = glob.glob(calib_dir)
    if not images:
        print('Warning: No calibration images found in', calib_dir)

    success_count = 0
    img_shape = None

    for fname in images:
        img = cv2.imread(fname)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None: img_shape = gray.shape[::-1]
        
        ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)
            success_count += 1

    print(f'Corners found in {success_count}/{len(images)} images')

    if success_count > 0:
        if show_visualizations:
            plt.figure(figsize=(15, 10))
            sample_imgs = images[:6]
            for i, fname in enumerate(sample_imgs):
                img = cv2.imread(fname)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
                if ret:
                    cv2.drawChessboardCorners(img, (cols, rows), corners, ret)
                    plt.subplot(2, 3, i+1)
                    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    plt.axis('off')
            plt.tight_layout()
            plt.show()

        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
        print('Camera Matrix K:')
        print(np.round(mtx, 2))
        print('\nDistortion Coefficients:')
        print(np.round(dist, 4))
        print(f'\nRMS Reprojection Error: {ret:.4f} px')
        
        fx, fy = mtx[0,0], mtx[1,1]
        cx, cy = mtx[0,2], mtx[1,2]
        print(f'Focal length: fx = {fx:.1f} px, fy = {fy:.1f} px')
        print(f'Principal point: cx = {cx:.1f}, cy = {cy:.1f}')

        if show_visualizations:
            mean_error = 0
            errors = []
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                errors.append(error)
                mean_error += error
            
            print(f'Total mean error: {mean_error/len(objpoints):.4f} px')
            plt.bar(range(len(errors)), errors)
            plt.axhline(y=mean_error/len(objpoints), color='r', linestyle='-')
            plt.xlabel('Image Index')
            plt.ylabel('Reprojection Error (px)')
            plt.title('Per-Image Reprojection Error')
            plt.show()

            if len(images) > 0:
                img = cv2.imread(images[0])
                h, w = img.shape[:2]
                newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))
                dst = cv2.undistort(img, mtx, dist, None, newcameramtx)
                x, y, w_roi, h_roi = roi
                dst = dst[y:y+h_roi, x:x+w_roi]
                
                plt.figure(figsize=(12, 6))
                plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title('Original')
                plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(dst, cv2.COLOR_BGR2RGB)); plt.title('Undistorted')
                plt.show()

        return mtx, dist, img_shape, success_count
    else:
        return None, None, None, 0
