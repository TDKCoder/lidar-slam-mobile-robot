import numpy as np
from scipy import linalg
from scipy.spatial import KDTree

def Kabsch_alg(target_centered, source_centered):
    """
    Computes the optimal rotation using the U @ Vt convention.
    Convention: H = target^T @ source
    """
    # 1. Compute cross-covariance matrix
    # (3, N) @ (N, 3) --> (3, 3)
    H = target_centered.T @ source_centered
    
    # 2. Singular Value Decomposition
    U, S, Vt = linalg.svd(H)
    
    # 3. Handle reflections to ensure a right-handed coordinate system
    # We check the determinant of the product to see if we've "flipped"
    d = np.linalg.det(U @ Vt)
    rectifier = np.eye(3)
    rectifier[2, 2] = np.sign(d)
    
    # 4. Final Rotation Matrix
    # R = U @ rectifier @ V^T
    R = U @ rectifier @ Vt
    
    return R

def ICP(target, source, max_iterations=50, tolerance=1e-5):
    # Setup
    tree = KDTree(target)
    R_final = np.eye(3)
    p_final = np.zeros((3,))
    
    # Initial guess: align centroids
    t_source = source.copy()
    prev_error = float('inf')

    for i in range(max_iterations):
        if i % 10 == 0:
            print(f"Iteration {i}, mean error: {prev_error:.6f}")
        # 1. Find correspondences (Closest points)
        distances, indices = tree.query(t_source)
        target_matched = target[indices]
        
        # Check convergence
        mean_error = np.mean(distances)
        if abs(prev_error - mean_error) < tolerance:
            print(f"Converged at iteration {i}")
            break
        prev_error = mean_error

        # 2. Compute Centroids
        mu_target = np.mean(target_matched, axis=0)
        mu_source = np.mean(t_source, axis=0)
        
        # 3. Center points
        target_centered = target_matched - mu_target
        source_centered = t_source - mu_source

        # 4. Get Rotation via SVD (The fixed Kabsch logic)
        R = Kabsch_alg(target_centered, source_centered)
        
        # 5. Get Translation
        p = mu_target - R @ mu_source
        
        # 6. Update the source cloud and accumulate transformation
        t_source = (R @ t_source.T).T + p
        R_final = R @ R_final
        p_final = R @ p_final + p

    # Create the 4x4 Pose Matrix
    pose = np.eye(4)
    pose[:3, :3] = R_final
    pose[:3, 3] = p_final
    return pose