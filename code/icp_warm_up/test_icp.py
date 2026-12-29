import os

# 1. Tell the notebook where the Windows display is
os.environ['DISPLAY'] = ':0'

# 2. Force X11 backend (avoids the Wayland cursor error)
os.environ['XDG_SESSION_TYPE'] = 'x11'

# 3. Use Software Rendering if the GPU link is still failing GLEW
# This is usually the "magic fix" for GLEW initialization in WSL notebooks
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'

import numpy as np
from utils import read_canonical_model, load_pc, visualize_icp_result
from ICP import ICP

if __name__ == "__main__":
  obj_name = 'drill' # drill or liq_container
  num_pc = 4 # number of point clouds

  source_pc = read_canonical_model(obj_name)

  for i in range(num_pc):
    if obj_name == 'liq_container' and i == 0:
      continue # skip the first point cloud for liquid container since it's empty
    target_pc = load_pc(obj_name, i)

    # estimated_pose, you need to estimate the pose with ICP
    pose = ICP(target_pc, source_pc, max_iterations=300, tolerance=1e-15)

    # visualize the estimated result
    visualize_icp_result(source_pc, target_pc, pose)

