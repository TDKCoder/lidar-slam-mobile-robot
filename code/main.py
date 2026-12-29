import os
import cv2
import numpy as np
from scipy import linalg
import matplotlib.pyplot as plt

# Custom Modules
from load_data import load_data
from icp_slam import ICP_2D
from kinematics import preprocess_kinematics
from gtsam_optimizer import optimize_trajectory
from mapping import project_and_transform, update_2d_grid

def find_last_t(timestamp_list, time):
    """ Synchronizes timestamps across arrays. """
    t = 0
    while t < len(timestamp_list) and timestamp_list[t] < time:
        t += 1
    return t - 1

def load_rgb_image(dataset, index):
    """ Loads a single RGB image from the dataset folder. """
    filepath = f"../data/dataRGBD/RGB{dataset}/rgb{dataset}_{index + 1}.png"
    if os.path.exists(filepath):
        img = cv2.imread(filepath)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None

def load_depth_image(dataset, index):
    """ Loads a 16-bit Disparity image and converts it to metric Depth. """
    filepath = f"../data/dataRGBD/Disparity{dataset}/disparity{dataset}_{index + 1}.png"
    if os.path.exists(filepath):
        disparity = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        depth = -0.00304 * disparity + 3.31 
        return depth
    return None

if __name__ == "__main__":
    DATASET_NUM = 21
    
    # --- 1. Load & Pre-process Data ---
    print(f"Loading dataset {DATASET_NUM}...")
    (encoder_counts, encoder_stamps, lidar_angle_min, lidar_angle_max, lidar_angle_increment, 
     lidar_range_min, lidar_range_max, lidar_ranges, lidar_stamps, imu_angular_velocity, 
     imu_linear_acceleration, imu_stamps, disp_stamps, rgb_stamps) = load_data(DATASET_NUM)
    
    speed, yaw = preprocess_kinematics(encoder_counts, encoder_stamps, imu_angular_velocity)
    
    ang_min, ang_inc = np.squeeze(lidar_angle_min), np.squeeze(lidar_angle_increment)
    angles = ang_min + np.arange(lidar_ranges.shape[0]) * ang_inc
    valid_rays = (lidar_ranges >= np.squeeze(lidar_range_min)) & (lidar_ranges <= np.squeeze(lidar_range_max))
    
    lidar_x = lidar_ranges * np.cos(angles)[:, np.newaxis]
    lidar_y = lidar_ranges * np.sin(angles)[:, np.newaxis]

    N_scans = lidar_stamps.shape[0]
    scan_matching_pose = np.zeros((3, 3, N_scans))
    scan_matching_pose[:, :, 0] = np.eye(3)
    
    # The list of edges to feed to GTSAM
    graph_edges = []
    
    # --- 2. FRONT-END: Odometry, ICP, and Loop Closure Detection ---
    print("Starting Front-End SLAM (Odometry + ICP + Loop Closures)...")
    
    # Hyperparameters for Loop Closure
    MSE_THRESHOLD = 0.15      # Consistency check threshold
    PROXIMITY_DIST = 1.0      # Meters to trigger proximity check
    PROXIMITY_COOLDOWN = 100  # Avoid matching with very recent poses
    
    for t in range(1, N_scans):
        # 1. Odometry Prediction
        tau = lidar_stamps[t] - lidar_stamps[t-1]
        k, l = find_last_t(encoder_stamps, lidar_stamps[t-1]), find_last_t(imu_stamps, lidar_stamps[t-1])
        curr_speed, curr_yaw = (speed[k] if k >= 0 else 0), (yaw[l] if l >= 0 else 0)
        
        T_odom_guess = linalg.expm(np.array([[0, -curr_yaw, curr_speed], [curr_yaw, 0, 0], [0, 0, 0]]) * tau)
        
        curr_valid, prev_valid = valid_rays[:, t], valid_rays[:, t-1]
        curr_local = np.vstack((lidar_x[curr_valid, t], lidar_y[curr_valid, t])).T
        prev_local = np.vstack((lidar_x[prev_valid, t-1], lidar_y[prev_valid, t-1])).T
        
        # 2. Standard Sequential ICP
        if curr_local.shape[0] > 10 and prev_local.shape[0] > 10:
            delta_T, mse = ICP_2D(prev_local, curr_local, T_initial=T_odom_guess)
        else:
            delta_T = T_odom_guess
            
        scan_matching_pose[:,:,t] = scan_matching_pose[:,:,t-1] @ delta_T
        graph_edges.append((t-1, t, delta_T, False)) # Add standard odometry edge
        
        # ==========================================================
        # LOOP CLOSURE DETECTION 
        # ==========================================================
        
        # A. Fixed-Interval Loop Closure (e.g., every 10 poses)
        if t % 10 == 0 and t >= 10:
            k_idx = t - 10
            k_valid = valid_rays[:, k_idx]
            k_local = np.vstack((lidar_x[k_valid, k_idx], lidar_y[k_valid, k_idx])).T
            
            # Initial guess is the difference between current estimated global poses
            T_guess_loop = linalg.inv(scan_matching_pose[:,:,k_idx]) @ scan_matching_pose[:,:,t]
            T_loop, loop_mse = ICP_2D(k_local, curr_local, T_initial=T_guess_loop)
            
            # Consistency Check
            if loop_mse < MSE_THRESHOLD:
                graph_edges.append((k_idx, t, T_loop, True))
                
        # B. Proximity-Based Loop Closure (Check every 5 poses to save compute time)
        if t % 5 == 0 and t > PROXIMITY_COOLDOWN:
            current_xy = scan_matching_pose[:2, 2, t]
            
            # Check historical poses (stepping back through time)
            for k_idx in range(0, t - PROXIMITY_COOLDOWN, 10):
                past_xy = scan_matching_pose[:2, 2, k_idx]
                
                if np.linalg.norm(current_xy - past_xy) < PROXIMITY_DIST:
                    k_valid = valid_rays[:, k_idx]
                    k_local = np.vstack((lidar_x[k_valid, k_idx], lidar_y[k_valid, k_idx])).T
                    
                    T_guess_loop = linalg.inv(scan_matching_pose[:,:,k_idx]) @ scan_matching_pose[:,:,t]
                    T_loop, loop_mse = ICP_2D(k_local, curr_local, T_initial=T_guess_loop)
                    
                    # Consistency Check
                    if loop_mse < MSE_THRESHOLD:
                        graph_edges.append((k_idx, t, T_loop, True))
                        break # Only add one proximity loop closure per current scan
                        
        if t % 100 == 0:
            print(f"Step {t}/{N_scans} | Graph Edges: {len(graph_edges)}")

    

    # --- 3. BACK-END: GTSAM Factor Graph Optimization ---
    print("\nRunning Part 4 Factor Graph Optimization...")
    optimized_poses = optimize_trajectory(scan_matching_pose, graph_edges)

    # --- 4. MAPPING: GENERATE TEXTURE AND OCCUPANCY GRIDS ---
    print("\nBuilding Texture and Occupancy Maps...")
    MAP_SIZE = 1000
    texture_map = np.zeros((MAP_SIZE, MAP_SIZE, 3))
    occ_map = np.zeros((MAP_SIZE, MAP_SIZE)) # Initialize the Occupancy Grid

    for t in range(1, N_scans):
        depth_idx = find_last_t(disp_stamps, lidar_stamps[t])
        
        if depth_idx >= 0 and abs(disp_stamps[depth_idx] - lidar_stamps[t]) < 0.1:
            rgb_idx = find_last_t(rgb_stamps, disp_stamps[depth_idx])
            
            depth_img = load_depth_image(DATASET_NUM, depth_idx)
            rgb_img = load_rgb_image(DATASET_NUM, rgb_idx)
            
            if depth_img is not None and rgb_img is not None:
                P_world, colors = project_and_transform(depth_img, rgb_img, optimized_poses[:,:,t])
                
                # Update both maps identically, but omit colors for the occupancy grid
                texture_map = update_2d_grid(texture_map, P_world, colors=colors)
                occ_map = update_2d_grid(occ_map, P_world, colors=None)
                
        if t % 500 == 0:
            print(f"Mapped {t}/{N_scans} frames.")

    # --- 5. VISUALIZATION ---
    print("SLAM Complete. Visualizing Trajectories and Maps...")
    
    # Calculate grid coordinates for trajectories
    raw_x = scan_matching_pose[0, 2, :] / 0.05 + (MAP_SIZE/2)
    raw_y = scan_matching_pose[1, 2, :] / 0.05 + (MAP_SIZE/2)
    
    opt_x = optimized_poses[0, 2, :] / 0.05 + (MAP_SIZE/2)
    opt_y = optimized_poses[1, 2, :] / 0.05 + (MAP_SIZE/2)

    # Set up Side-by-Side Plots
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Plot 1: Texture Map
    axes[0].imshow(texture_map, origin='lower')
    axes[0].plot(raw_x, raw_y, color='blue', linewidth=1.5, alpha=0.5, label='Raw ICP')
    axes[0].plot(opt_x, opt_y, color='red', linewidth=2.0, label='GTSAM Optimized')
    axes[0].set_title(f"Texture Map (Dataset {DATASET_NUM})")
    axes[0].legend()
    
    # Plot 2: Occupancy Grid Map (Grayscale)
    axes[1].imshow(occ_map, origin='lower', cmap='gray')
    axes[1].plot(raw_x, raw_y, color='blue', linewidth=1.5, alpha=0.5, label='Raw ICP')
    axes[1].plot(opt_x, opt_y, color='red', linewidth=2.0, label='GTSAM Optimized')
    axes[1].set_title(f"Occupancy Grid Map (Dataset {DATASET_NUM})")
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()


    # =========================================================================
# 1. CALCULATE PURE ODOMETRY TRAJECTORY (For Comparison)
# =========================================================================
# We need to integrate the speed and yaw just like the robot would 
# without any LiDAR corrections to see how bad the drift gets.
pure_odom_pose = np.zeros((3, 3, N_scans))
pure_odom_pose[:, :, 0] = np.eye(3)

for t in range(1, N_scans):
    tau = lidar_stamps[t] - lidar_stamps[t-1]
    k, l = find_last_t(encoder_stamps, lidar_stamps[t-1]), find_last_t(imu_stamps, lidar_stamps[t-1])
    curr_speed, curr_yaw = (speed[k] if k >= 0 else 0), (yaw[l] if l >= 0 else 0)
    
    se2_matrix = np.array([
        [0, -curr_yaw, curr_speed],
        [curr_yaw, 0, 0],
        [0, 0, 0]
    ])
    T_odom_step = linalg.expm(se2_matrix * tau)
    pure_odom_pose[:, :, t] = pure_odom_pose[:, :, t-1] @ T_odom_step

# Extract X and Y coordinates for plotting
odom_x = pure_odom_pose[0, 2, :]
odom_y = pure_odom_pose[1, 2, :]

icp_x = scan_matching_pose[0, 2, :]
icp_y = scan_matching_pose[1, 2, :]

opt_x = optimized_poses[0, 2, :]
opt_y = optimized_poses[1, 2, :]

# =========================================================================
# 2. PLOT 1: ODOMETRY VS. SCAN MATCHING
# =========================================================================
plt.figure(figsize=(10, 8))
plt.plot(odom_x, odom_y, 'g--', label='Pure Odometry (Part 1)', linewidth=2)
plt.plot(icp_x, icp_y, 'b-', label='ICP Scan Matching (Part 2)', linewidth=2)

plt.title("Trajectory Comparison: Odometry vs. ICP Scan Matching")
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()

# =========================================================================
# 3. PLOT 2: THE FACTOR GRAPH (Optimized Trajectory + Loop Closures)
# =========================================================================
plt.figure(figsize=(10, 8))

# Plot the base trajectory (The "Nodes" of the factor graph)
plt.plot(opt_x, opt_y, 'k-', label='GTSAM Optimized Trajectory', linewidth=2)

# Plot the Odometry Edges and Loop Closure Edges
loop_closure_plotted = False
for edge in graph_edges:
    node_i, node_j, _, is_loop_closure = edge
    
    # Get the coordinates of the two connected nodes
    x_pair = [opt_x[node_i], opt_x[node_j]]
    y_pair = [opt_y[node_i], opt_y[node_j]]
    
    if is_loop_closure:
        # Draw a red line connecting the loop closure nodes
        if not loop_closure_plotted:
            plt.plot(x_pair, y_pair, 'r-', linewidth=1.5, alpha=0.8, label='Loop Closure Edges')
            loop_closure_plotted = True
        else:
            plt.plot(x_pair, y_pair, 'r-', linewidth=1.5, alpha=0.8)

plt.title("Factor Graph Visualization (Nodes and Loop Closure Edges)")
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()