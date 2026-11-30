from __future__ import annotations

import argparse
import os
import time
from utils.utils import *


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], help="levels to run (1, 2, 3)")
    parser.add_argument("--render", choices=["offline", "online"], default="offline",
                        help="offline: no window, images through EGL; online: open the MuJoCo viewer")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="online only: simulated seconds per real second (0 = as fast as possible)")
    parser.add_argument("--cameras", nargs="*", default=None, choices=["head", "wrist"],
                        help="online only: draw the cameras' colour images in the viewer, bottom-left. --cameras alone: "
                             "both (head, wrist); --cameras wrist: only that one; without the flag: none "
                             "(each image slows the window down)")
    parser.add_argument("--save-images", metavar="DIR", default=None,
                        help="save the camera images the solution uses (head at the localization, its blobs, every "
                             "wrist reading) in DIR/<scene id>/")
    parser.add_argument("--step", action="store_true",
                        help="debug: wait for Enter before every motion of the arm and of the gripper "
                             "(type c and Enter to continue without pauses)")
    args = parser.parse_args()
    # --cameras alone gives [] -> both cameras; no --cameras gives None -> none
    args.cameras = [] if args.cameras is None else (args.cameras or ["head", "wrist"])
    return args


def main() -> None:
    args = parse_args()
    # env/__init__.py sets MUJOCO_GL=egl only if it is not set yet: a window needs GLFW, so set it before the import.
    os.environ["MUJOCO_GL"] = "glfw" if args.render == "online" else "egl"

    import solution
    from env import OutOfTime, Sim, load_scenes
    from controller import Controller
    from utils.arm_controller import ArmController
    ArmController.STEP_BY_STEP = args.step

    for level in args.levels[:1]:
        for scene_level in load_scenes(level):
            print(f"Running scene_level {scene_level['id']} (level {level}) with render={args.render} and speed={args.speed}")
            sim = Sim(scene_level)
            # the controller that solution.run creates saves its camera images here (None: nothing saved)
            Controller.DEBUG_DIR = None if args.save_images is None else os.path.join(args.save_images,
                                                                                     scene_level["id"])
            viewer = attach_viewer(sim, args.speed, cameras=args.cameras) if args.render == "online" else None
            try:
                solution.run(sim)
            except OutOfTime:
                print(f"{scene_level['id']}: out of time")
            finally:
                # always, also after OutOfTime or an error: close the viewer before the simulation
                if viewer is not None:
                    close_viewer(viewer)
                # free the cameras' renderers
                sim.close()
            


if __name__ == "__main__":
    main()
