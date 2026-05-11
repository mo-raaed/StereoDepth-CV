import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def interactive_depth_estimation(rectL, rectR, mtx, baseline_mm, ground_truth):
    print("Interactive Point Selection for Left Image & Auto-matching for Right Image!")
    correspondences = {}

    object_names = list(ground_truth.keys())
    left_points = []
    
    # Create a downscaled version for display so it fits on screen
    scale = 1000.0 / rectL.shape[1]
    disp_img = cv2.resize(rectL, (0,0), fx=scale, fy=scale)
    
    print("A window will pop up! Please CLICK on the 4 objects in order:")
    for name in object_names:
        print(f" -> {name}")
        
    def select_pt(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            left_points.append((int(x / scale), int(y / scale)))
            cv2.circle(disp_img, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow("Click the objects! (Press ENTER when done)", disp_img)
            
    cv2.namedWindow("Click the objects! (Press ENTER when done)")
    cv2.setMouseCallback("Click the objects! (Press ENTER when done)", select_pt)
    
    while True:
        cv2.imshow("Click the objects! (Press ENTER when done)", disp_img)
        key = cv2.waitKey(1) & 0xFF
        if key == 13 or len(left_points) == len(object_names): # Enter key or 4 points
            break
            
    cv2.destroyAllWindows()
    
    if len(left_points) != len(object_names):
        print(f"Warning: You selected {len(left_points)} points instead of {len(object_names)}.")
    
    # Automatic Template Matching for Right Image
    gray_L_full = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    gray_R_full = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
    patch_size = 200 # large patch for high-res images
    
    for i, ptL in enumerate(left_points):
        if i >= len(object_names): break
        name = object_names[i]
        
        xL, yL = ptL
        y_min = max(0, yL - patch_size)
        y_max = min(gray_L_full.shape[0], yL + patch_size)
        x_min = max(0, xL - patch_size)
        x_max = min(gray_L_full.shape[1], xL + patch_size)
        
        template = gray_L_full[y_min:y_max, x_min:x_max]
        
        # Search region in Right Image (along epipolar line)
        search_x_min = max(0, xL - 2500) 
        search_x_max = min(gray_R_full.shape[1], xL + 100)
        search_region = gray_R_full[y_min:y_max, search_x_min:search_x_max]
        
        if search_region.shape[0] < template.shape[0] or search_region.shape[1] < template.shape[1]:
            correspondences[name] = {'left_pt': ptL, 'right_pt': ptL}
            continue
            
        res = cv2.matchTemplate(search_region, template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        
        xR = max_loc[0] + search_x_min + (xL - x_min)
        yR = max_loc[1] + y_min + (yL - y_min)
        
        correspondences[name] = {'left_pt': ptL, 'right_pt': (xR, yR)}
        
    vizL = rectL.copy()
    vizR = rectR.copy()
    colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0)]
    
    print("\nAuto-matched correspondences:")
    for i, (obj, pts) in enumerate(correspondences.items()):
        print(f"  {obj}: Left {pts['left_pt']} -> Right {pts['right_pt']}")
        cv2.circle(vizL, pts['left_pt'], 40, colors[i%len(colors)], -1)
        cv2.circle(vizR, pts['right_pt'], 40, colors[i%len(colors)], -1)
        
    plt.figure(figsize=(15, 7))
    plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(vizL, cv2.COLOR_BGR2RGB)); plt.title('Interactive Left Points')
    plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(vizR, cv2.COLOR_BGR2RGB)); plt.title('Auto-matched Right Points')
    plt.show()

    # Calculate depths
    calculated_depths = {}
    f = mtx[0,0] # focal length in pixels
    print(f'\nFocal Length (f): {f:.2f} px\nBaseline (B): {baseline_mm} mm\n')
    
    for obj, pts in correspondences.items():
        xl = pts['left_pt'][0]
        xr = pts['right_pt'][0]
        d = xl - xr
        
        if d > 0:
            Z = (f * baseline_mm) / d
            calculated_depths[obj] = Z
            print(f'--- {obj} ---')
            print(f'  Left X: {xl}, Right X: {xr}')
            print(f'  Disparity d: {d} px')
            print(f'  Depth Z = ({f:.1f} * {baseline_mm}) / {d} = {Z:.1f} mm\n')
            
    # Calculate errors
    results = []
    for obj in ground_truth.keys():
        real = ground_truth[obj]['real_depth_mm']
        calc = calculated_depths.get(obj, 0)
        abs_err = abs(real - calc)
        pct_err = (abs_err / real) * 100 if real > 0 else 0
        
        results.append({
            'Object': obj,
            'Real Depth (mm)': real,
            'Calculated Depth (mm)': calc,
            'Absolute Error (mm)': abs_err,
            '% Error': pct_err
        })
        
    df_results = pd.DataFrame(results)
    print(df_results.to_string())
    
    df_plot = df_results.set_index('Object')[['Real Depth (mm)', 'Calculated Depth (mm)']]
    df_plot.plot(kind='bar', figsize=(10,6))
    plt.ylabel('Depth (mm)')
    plt.title('Measured vs Calculated Depth')
    plt.show()
    
    return df_results
