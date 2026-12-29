# Data

The sensor logs (about 2 GB including the RGB-D images) are not included in this repository. They were provided as part of the course. The code expects this layout:

```
data/
  Encoders{20,21}.npz   # 4xN wheel encoder counts (FR, FL, RR, RL) + timestamps
  Hokuyo{20,21}.npz     # 2-D LiDAR ranges (1081 beams over 270°) + scan metadata + timestamps
  Imu{20,21}.npz        # angular velocity [rad/s], linear acceleration [g] + timestamps
  Kinect{20,21}.npz     # RGB and disparity image timestamps
  dataRGBD/
    RGB{20,21}/rgb{20,21}_{k}.png
    Disparity{20,21}/disparity{20,21}_{k}.png
```
