import numpy as np
import gtsam

def se2_to_gtsam_pose2(se2_matrix):
    x, y = se2_matrix[0, 2], se2_matrix[1, 2]
    theta = np.arctan2(se2_matrix[1, 0], se2_matrix[0, 0])
    return gtsam.Pose2(x, y, theta)

def gtsam_pose2_to_se2(pose2):
    x, y, theta = pose2.x(), pose2.y(), pose2.theta()
    return np.array([
        [np.cos(theta), -np.sin(theta), x],
        [np.sin(theta),  np.cos(theta), y],
        [0.0,            0.0,           1.0]
    ])

def optimize_trajectory(initial_poses_se2, edges):
    """
    initial_poses_se2: Shape (3, 3, N)
    edges: List of tuples -> (node_i, node_j, T_ij_matrix, is_loop_closure_boolean)
    """
    graph = gtsam.NonlinearFactorGraph()
    initial_estimates = gtsam.Values()

    # Noise Models (Tune these if needed)
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6, 1e-6]))
    odom_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 0.02]))
    loop_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.1, 0.1, 0.05])) 

    # 1. Add Prior Node (t=0)
    start_pose = se2_to_gtsam_pose2(initial_poses_se2[:, :, 0])
    graph.add(gtsam.PriorFactorPose2(0, start_pose, prior_noise))

    # 2. Add Initial Estimates for all nodes
    N = initial_poses_se2.shape[2]
    for i in range(N):
        initial_estimates.insert(i, se2_to_gtsam_pose2(initial_poses_se2[:, :, i]))

    # 3. Add Edges (Odometry + Loop Closures)
    for (i, j, T_ij, is_loop) in edges:
        noise = loop_noise if is_loop else odom_noise
        graph.add(gtsam.BetweenFactorPose2(i, j, se2_to_gtsam_pose2(T_ij), noise))

    # 4. Optimize
    print(f"Optimizing {N} poses with {len(edges)} total edges...")
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_estimates)
    result = optimizer.optimize()

    # 5. Extract Optimized Trajectory
    optimized_trajectory = np.zeros_like(initial_poses_se2)
    for i in range(N):
        optimized_trajectory[:, :, i] = gtsam_pose2_to_se2(result.atPose2(i))

    return optimized_trajectory