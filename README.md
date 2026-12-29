# LiDAR-Based SLAM for a Mobile Robot

**Building a map of an indoor environment while simultaneously working out where the robot is in it, by fusing wheel odometry, an IMU, a 2-D LiDAR, and an RGB-D camera.**

A differential-drive robot drives through a building. Its wheel encoders and gyroscope give a dead-reckoning estimate that drifts. Scan matching between consecutive LiDAR scans corrects much of that drift, and a pose-graph optimizer with loop closures makes the whole trajectory globally consistent. The optimized trajectory is then used to project RGB-D camera data into a top-down texture map and an occupancy map of the floor.

<p align="center">
  <img src="results/OccandText20.png" width="900" alt="Texture map and occupancy grid with raw ICP and GTSAM-optimized trajectories">
  <br><em>Dataset 20: floor texture map (left) and occupancy map (right) with the raw ICP trajectory (blue) and the pose-graph-optimized trajectory (red).</em>
</p>

## Highlights

- **Odometry:** differential-drive motion model built from four wheel encoders and the IMU yaw rate, integrated on SE(2) with the matrix exponential.
- **Scan matching:** 2-D Iterative Closest Point (ICP) using KD-tree nearest neighbours and SVD-based (Kabsch) alignment, warm-started from the odometry prediction.
- **Loop closure:** fixed-interval and proximity-based candidates, accepted only when the ICP fit error is below a threshold.
- **Pose-graph optimization:** odometry and loop-closure constraints assembled into a GTSAM factor graph and solved with Levenberg–Marquardt.
- **Mapping:** RGB-D depth back-projected through the camera intrinsics and extrinsics into the world frame, producing a 5 cm-resolution floor texture map and occupancy map.
- **3-D ICP warm-up:** object pose estimation by aligning a canonical point-cloud model (a drill and a liquid container) to partial depth observations.

## Results

| Odometry vs. scan matching | Pose graph with loop closures |
|:---:|:---:|
| <img src="results/outputtraj20.png" width="420" alt="Pure odometry vs ICP trajectory"> | <img src="results/FactorGraph21.png" width="420" alt="GTSAM-optimized trajectory with loop-closure edges"> |
| Wheel/IMU odometry alone (green) drifts several metres. ICP scan matching (blue) produces a much more consistent trajectory. | GTSAM-optimized trajectory for dataset 21, with the accepted loop-closure constraints drawn in red. |

Maps for dataset 21 and the estimated x/y/θ over time are in [`results/`](results/).

## Repository structure

```
code/
  main.py             # full pipeline: odometry -> ICP -> loop closure -> GTSAM -> maps
  kinematics.py       # encoder ticks + IMU yaw rate -> linear and angular velocity
  icp_slam.py         # 2-D ICP with Kabsch/SVD alignment and fitness score
  gtsam_optimizer.py  # factor-graph construction and Levenberg-Marquardt optimization
  mapping.py          # RGB-D back-projection and 2-D texture/occupancy grids
  load_data.py        # dataset loader
  pr2_utils.py        # Bresenham ray tracing and plotting helpers (provided)
  playground.ipynb    # development notebook
  icp_warm_up/        # 3-D ICP object pose estimation (code + sample point clouds)
results/              # maps and trajectory figures for datasets 20 and 21
report/               # project report (PDF)
data/                 # dataset location (not included, see data/README.md)
```

## Getting started

GTSAM's Python bindings depend on specific versions, so a dedicated conda environment is recommended:

```bash
conda create -n lidar_slam python=3.10 -y
conda activate lidar_slam
conda install -c conda-forge gtsam -y
pip install "numpy==1.22.1" scipy matplotlib opencv-python
pip install open3d            # only needed for the 3-D ICP warm-up visualization

# place the dataset under data/ (see data/README.md)
cd code
python main.py                # set DATASET_NUM (20 or 21) at the top of the main block
```

To run the 3-D ICP warm-up:

```bash
cd code/icp_warm_up
python test_icp.py
```

## Report

The problem formulation, technical approach, and the maps and trajectories for both datasets are written up in [`report/LiDAR_SLAM_Report.pdf`](report/LiDAR_SLAM_Report.pdf).

## Tech stack

Python · NumPy · SciPy (KD-tree, SVD, matrix exponential) · GTSAM · OpenCV · Open3D · Matplotlib

---

<sub>Developed as a course project for ECE 276A: Sensing & Estimation in Robotics at UC San Diego (Winter 2026). The datasets, `pr2_utils.py`, and the ICP warm-up data and visualization utilities were provided by the course.</sub>
