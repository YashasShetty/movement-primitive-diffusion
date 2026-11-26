import numpy as np
from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import BimanualTissueManipulationEnv, ActionType, ObservationType, RenderMode
import sys
for k in [float(v) for v in sys.argv[1:]]:
    env = BimanualTissueManipulationEnv(render_mode=RenderMode.HEADLESS, observation_type=ObservationType.STATE, action_type=ActionType.POSITION,
                                        create_scene_kwargs={"tissue_stiffness": k}, time_step=0.01, frame_skip=10, settle_steps=50)
    env.reset(seed=0)
    ff = env.tissue.tissue_spring_force_field_node
    start = env.get_gripper_state()
    markers0 = env.tissue.get_marker_positions()[:, :2].copy()
    out = []
    # Pull both grippers outwards and back (pd state: pan angle, depth); same scripted action at every stiffness
    for t in range(40):
        a = start + np.array([-10.0, -20.0, 10.0, -20.0]) * min(1.0, (t + 1) / 20)
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        out.append((info["tissue_p99_strain"], info["tissue_max_strain"], info["force_on_tissue"]))
    out = np.array(out)
    m = env.tissue.get_marker_positions()[:, :2]
    print(f"k={k:6.1f} stiffness_attr={float(np.array(ff.trianglesStiffness.value).ravel()[0]) if hasattr(ff,'trianglesStiffness') else 'n/a'} "
          f"edges={len(env.tissue_edges)} strain at reset p99/max={out[0,0]:.4f}/{out[0,1]:.4f} end p99/max={out[-1,0]:.3f}/{out[-1,1]:.3f} "
          f"peak force={out[:,2].max():.4f} markers moved={np.round(m - markers0, 2).ravel()}  final markers={np.round(m,2).ravel()}")
    env.close()
