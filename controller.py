from utils.perception import Perception
from utils.perception_utils import camera_pose, draw_blobs, save_debug_images


class Controller():
    def __init__(self, sim, debug_dir=None):
        """debug_dir: if given, the camera images are saved there; None (default) saves nothing."""
        self.sim = sim
        self.step_count = 0
        self.debug_dir = debug_dir

        # create a perception module instance
        self.perception_wrist = Perception(K_depth=sim.intrinsics("depth"),
                                           K_color=sim.intrinsics("color"), debug_dir=debug_dir)
        self.perception_head = Perception(K_depth=sim.intrinsics("depth"),
                                          K_color=sim.intrinsics("color"), debug_dir=debug_dir)
        self.controller = None

    def localize(self):
        """Finds the bin and the objects in the head camera's images. Returns (bin blob, list of object blobs);
        each blob's "xyz" is its position in the base frame (see Perception.get_object_positions)."""
        color_image = self.sim.color(camera="head")
        depth_image = self.sim.depth(camera="head")
        result = self.perception_head.get_object_positions(color_image, depth_image, camera_pose(self.sim, "head"))

        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "head", color_image, depth_image)
            save_debug_images(self.debug_dir, "head_blobs", draw_blobs(color_image, result))
        b = result["bin"]
        print(f"bin at {None if b is None else b['xyz'].round(3)};\n {len(result['objects'])} objects:")
        for o in result["objects"]:
            print(f"   at {None if o['xyz'] is None else o['xyz'].round(3)}, hue {o['hue']:.2f}, {o['area']} px")
        return result["bin"], result["objects"]

    def step(self):
        
        if self.step_count == 0:
            # first step: localize the bin and the objects
            self.bin, self.objects = self.localize()
            
        
        # Implement your control logic here: the bin and the objects found at the start are in self.bin, self.objects

        # Increment the step count
        self.step_count += 1

        # Step the simulation
        self.sim.step()
