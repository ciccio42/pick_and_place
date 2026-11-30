import time

import numpy as np


def attach_viewer(sim, speed, cameras=(), camera_fps=10.0, camera_scale=2):
    """Opens the MuJoCo viewer on sim and wraps sim.step so that the window follows the simulation.
    env/ is not modified: only this Sim instance's step is replaced.

    cameras: the cameras whose colour images are drawn over the 3D view, side by side from the bottom-left corner, in
    this order, `camera_scale` times smaller than 848x480, refreshed about camera_fps times per real second; () for
    none. Only the colour images: sim.depth draws its noise from the scene's random generator, so calling it here
    would change the depth images the solution gets, and the results with and without the window would differ."""
    import threading

    import mujoco
    import mujoco.viewer

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    # The viewer runs in a daemon thread that the handle does not expose: keep it, to wait for it in close_viewer.
    viewer.threads = set(threading.enumerate()) - before
    step = sim.step
    start = {"wall": time.perf_counter(), "sim": sim.time}
    last_sync = [0.0]
    last_images = [-np.inf]

    def show_cameras():
        overlays, x = [], 0
        for cam in cameras:
            img = np.ascontiguousarray(sim.color(cam)[::camera_scale, ::camera_scale])
            h, w = img.shape[:2]
            overlays.append((mujoco.MjrRect(x, 0, w, h), img))
            x += w
        viewer.set_images(overlays)

    def step_and_show(n=1):
        step(n)
        if not viewer.is_running():         # window closed: keep simulating without it
            return
        now = time.perf_counter()
        if cameras and now - last_images[0] > 1 / camera_fps:
            show_cameras()
            last_images[0] = now
        if now - last_sync[0] > 1 / 60:     # ~60 frames per second are enough
            viewer.sync()
            last_sync[0] = now
        if speed > 0:                       # wait so that the simulation runs at `speed` x real time
            ahead = (sim.time - start["sim"]) / speed - (now - start["wall"])
            if ahead > 0:
                time.sleep(ahead)

    sim.step = step_and_show
    return viewer


def close_viewer(viewer):
    """Closes the window and waits for its thread: exiting while it is still shutting down crashes the process."""
    viewer.close()
    for thread in viewer.threads:
        thread.join(timeout=5)
