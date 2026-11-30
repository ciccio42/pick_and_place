import time

def attach_viewer(sim, speed):
    """Opens the MuJoCo viewer on sim and wraps sim.step so that the window follows the simulation.
    env/ is not modified: only this Sim instance's step is replaced."""
    import threading

    import mujoco.viewer

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    # The viewer runs in a daemon thread that the handle does not expose: keep it, to wait for it in close_viewer.
    viewer.threads = set(threading.enumerate()) - before
    step = sim.step
    start = {"wall": time.perf_counter(), "sim": sim.time}
    last_sync = [0.0]

    def step_and_show(n=1):
        step(n)
        if not viewer.is_running():         # window closed: keep simulating without it
            return
        now = time.perf_counter()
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