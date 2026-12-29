import numpy as np

def se2_to_se3(pose_2d):
    """ Converts a 3x3 SE(2) pose matrix into a 4x4 SE(3) pose matrix. """
    pose_3d = np.eye(4)
    pose_3d[0:2, 0:2] = pose_2d[0:2, 0:2]  
    pose_3d[0:2, 3] = pose_2d[0:2, 2]      
    return pose_3d

def get_camera_to_body_transform():
    """ Constructs the 4x4 SE(3) transformation matrix from Camera Frame to Robot Body Frame. """
    tx, ty, tz = 0.18, 0.005, 0.36
    r, p, y = 0.0, 0.36, 0.021
    
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    
    T_cam_to_body = np.eye(4)
    T_cam_to_body[:3, :3] = Rz @ Ry @ Rx 
    T_cam_to_body[:3, 3] = [tx, ty, tz]
    return T_cam_to_body

def project_and_transform(depth_image, rgb_image, pose_2d):
    """ Executes Part 3 and Part 4 using the provided depth formula. """
    H, W = depth_image.shape
    fs_u, fs_v = 585.05, 585.05
    c_u, c_v = 242.94, 315.84
    
    i, j = np.meshgrid(np.arange(W), np.arange(H))
    
    # 1. Depth to RGB mapping 
    dd = depth_image
    rgbi = np.round((526.37 * i + 19276.0 - 7877.07 * dd) / 585.051).astype(int) 
    rgbj = np.round((526.37 * j + 16662.0) / 585.051).astype(int)
    
    # Valid mask
    valid = (dd > 0.1) & (dd < 100.0) & \
            (rgbi >= 0) & (rgbi < rgb_image.shape[1]) & \
            (rgbj >= 0) & (rgbj < rgb_image.shape[0])
            
    i_valid, j_valid = i[valid], j[valid]
    rgbi_valid, rgbj_valid = rgbi[valid], rgbj[valid]
    Z_c = dd[valid]
    
    # 2. Project to 3D Camera Frame 
    X_c = (i_valid - c_u) * Z_c / fs_u
    Y_c = (j_valid - c_v) * Z_c / fs_v
    P_camera = np.vstack((X_c, Y_c, Z_c, np.ones_like(Z_c)))
    
    colors = rgb_image[rgbj_valid, rgbi_valid] / 255.0
    
    # 3. Transform to World Frame 
    T_cam_to_world = se2_to_se3(pose_2d) @ get_camera_to_body_transform()
    P_world = T_cam_to_world @ P_camera
    
    return P_world[:3, :], colors

def update_2d_grid(grid_map, P_world, colors=None, resolution=0.05, center_offset=500):
    """ Projects 3D world points down into a 2D Map (Texture or Occupancy). """
    X = P_world[0, :]
    Y = P_world[1, :]
    
    grid_x = np.round(X / resolution).astype(int) + center_offset
    grid_y = np.round(Y / resolution).astype(int) + center_offset
    
    valid = (grid_x >= 0) & (grid_x < grid_map.shape[1]) & \
            (grid_y >= 0) & (grid_y < grid_map.shape[0])
            
    grid_x, grid_y = grid_x[valid], grid_y[valid]
    
    if colors is not None:
        # FIXED: Removed the .T transpose so the mask correctly slices the N rows
        valid_colors = colors[valid]
        grid_map[grid_y, grid_x, :] = valid_colors
    else:
        # Binary occupancy logic (marks grid cells where points fall as 1.0)
        grid_map[grid_y, grid_x] = 1.0
        
    return grid_map