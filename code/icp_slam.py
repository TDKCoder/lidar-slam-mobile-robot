import numpy as np
from scipy import linalg
from scipy.spatial import KDTree

def Kabsch_alg(target_centered, source_centered):
    H = target_centered.T @ source_centered
    U, S, Vt = linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    rectifier = np.eye(2)
    rectifier[1, 1] = np.sign(d)
    return U @ rectifier @ Vt

def ICP_2D(m, z, max_iterations=50, tolerance=1e-5, T_initial=None):
    tree = KDTree(m)
    
    if T_initial is not None:
        R, p = T_initial[:2, :2], T_initial[:2, 2]
    else:
        R, p = np.eye(2), np.mean(m, axis=0) - np.mean(z, axis=0)
        
    prev_error = float('inf')
    mean_error = float('inf')
    
    for i in range(max_iterations):
        z_transformed = (R @ z.T).T + p
        distances, indices = tree.query(z_transformed)
        m_correspond = m[indices]
        
        mean_error = np.mean(distances)
        if abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error
        
        mu_m, mu_z = np.mean(m_correspond, axis=0), np.mean(z, axis=0)
        R = Kabsch_alg(m_correspond - mu_m, z - mu_z)
        p = mu_m - R @ mu_z
        
    T_final = np.eye(3)
    T_final[:2, :2] = R
    T_final[:2, 2] = p
    
    # RETURN MEAN ERROR (Fitness Score) for GTSAM consistency check
    return T_final, mean_error