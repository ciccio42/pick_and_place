"""Checks that this machine can run the test: versions, physics, off-screen colour and depth images."""
import os
import platform
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
XML = """<mujoco><visual><global offwidth="848" offheight="480"/></visual><worldbody><light pos="0 0 3"/>
<camera name="c" pos="0 -1 .6" xyaxes="1 0 0 0 .5 .86"/><geom type="plane" size="2 2 .1" rgba=".6 .6 .6 1"/>
<body pos="0 0 .5"><freejoint/><geom type="box" size=".1 .1 .1" rgba=".8 .2 .2 1"/></body></worldbody></mujoco>"""


def main():
    """Prints the versions and checks the physics and the off-screen colour and depth rendering."""
    print(f"system     {platform.system()} {platform.machine()}, Python {platform.python_version()}, {os.cpu_count()} CPUs")
    assert platform.system() == "Linux", "Linux is needed (a virtual machine is fine)"
    assert sys.version_info >= (3, 12), "Python 3.12 or later is needed"
    import mujoco
    import numpy as np
    import PIL
    import scipy
    print(f"libraries  mujoco {mujoco.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, pillow {PIL.__version__}")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    while data.time < 2:
        mujoco.mj_step(model, data)
    assert abs(data.qpos[2] - 0.1) < 0.005, f"physics: the box rests at {data.qpos[2]:.3f} m instead of 0.100"
    print("physics    ok")
    renderer = mujoco.Renderer(model, 480, 848)
    renderer.update_scene(data, "c")
    color = renderer.render()
    red = (color[..., 0] > 2 * color[..., 1].astype(int)).sum()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, "c")
    renderer.render()
    start = time.perf_counter()
    for _ in range(10):
        renderer.update_scene(data, "c")
        depth = renderer.render()
    ms = (time.perf_counter() - start) * 100
    assert red > 1000, "colour image: the red box is not in it"
    assert 0.5 < depth[240, 424] < 1.5, f"depth image: {depth[240, 424]:.2f} m at the centre"
    print(f"rendering  ok ({os.environ['MUJOCO_GL']}), {ms:.0f} ms per 848x480 depth image")
    if "--show" in sys.argv:
        show_images(color, depth)
    if "--viewer" in sys.argv:
        run_viewer(model, data, renderer)
    renderer.close()
    print("ALL OK")


def depth_to_grey(depth):
    """Depth in metres -> uint8 greyscale, near white and far black.

    Empty background sits at the far clipping plane (tens of metres): leave it black and
    stretch the grey scale over the scene only."""
    import numpy as np
    scene = depth < 0.9 * depth.max()
    near, far = (depth[scene].min(), depth[scene].max()) if scene.any() else (depth.min(), depth.max())
    return np.clip(255 * (far - depth) / max(far - near, 1e-9), 0, 255).astype(np.uint8), near, far


def show_images(color, depth):
    """Saves the colour and depth images as PNG next to this script and opens them in VS Code."""
    import shutil
    import subprocess
    from PIL import Image
    folder = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(folder, "check_color.png"), os.path.join(folder, "check_depth.png")]
    Image.fromarray(color).save(paths[0])
    grey, near, far = depth_to_grey(depth)
    Image.fromarray(grey).save(paths[1])
    print(f"images     saved {paths[0]} and {paths[1]} (depth {near:.2f}-{far:.2f} m)")
    if shutil.which("code"):
        subprocess.run(["code", *paths])


def run_viewer(model, data, renderer):
    """Opens mujoco.viewer on the check scene. Camera c's colour and depth images, re-rendered
    off-screen ~30 times a second, are overlaid in the bottom-left corner at half size.
    Double-click the box and Ctrl + right drag to push it; close the window to finish."""
    import mujoco
    import mujoco.viewer
    import numpy as np
    w, h = renderer.width // 2, renderer.height // 2
    print("viewer     open (close the window to finish)")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance, viewer.cam.elevation = 2.5, -25
        next_overlay = 0.0
        while viewer.is_running():
            start = time.perf_counter()
            mujoco.mj_step(model, data)
            if start >= next_overlay:
                next_overlay = start + 1 / 30
                renderer.disable_depth_rendering()
                renderer.update_scene(data, "c")
                color = renderer.render()[::2, ::2]
                renderer.enable_depth_rendering()
                renderer.update_scene(data, "c")
                grey = depth_to_grey(renderer.render())[0][::2, ::2]
                viewer.set_images([
                    (mujoco.MjrRect(0, 0, w, h), np.ascontiguousarray(color)),
                    (mujoco.MjrRect(w, 0, w, h), np.ascontiguousarray(np.stack([grey] * 3, axis=-1))),
                ])
            viewer.sync()
            remaining = model.opt.timestep - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
