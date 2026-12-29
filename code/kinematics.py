import numpy as np

def preprocess_kinematics(encoder_counts, encoder_stamps, imu_angular_velocity):
    """
    Converts raw encoder ticks into linear speed and extracts the IMU yaw rate.
    Uses the 0.0022 scale factor derived in the project workspace.
    """
    # 1. Compute wheel distances
    d_left = (encoder_counts[1] + encoder_counts[3]) / 2.0 * 0.0022
    d_right = (encoder_counts[0] + encoder_counts[2]) / 2.0 * 0.0022
    
    # 2. Compute timestamp deltas (Vectorized to avoid loop indentation errors)
    # np.diff calculates [t_1 - t_0, t_2 - t_1, ...] instantly
    tau = np.empty(encoder_stamps.shape[0])
    tau[0] = 0.025
    tau[1:] = np.diff(encoder_stamps) 
    
    # Calculate speed for all time steps at once
    speed = (d_left + d_right) / (2.0 * tau)
        
    # 3. Extract Z-axis IMU angular velocity
    yaw = imu_angular_velocity[2] 
    
    return speed, yaw