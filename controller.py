from utils.perception import Perception, save_debug_images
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
        

    def step(self):
        # Implement your control logic here
        # For example, you can access the simulation state and apply actions
        # Example: self.sim.set_action(action)
        
        
        
        # Increment the step count
        self.step_count += 1
        
        # Step the simulation
        self.sim.step()
        
        # 1. Get the images from simulation
        color_image = self.sim.color(camera="head")  # Get the color image from the  camera
        depth_image = self.sim.depth(camera="head")  # Get the depth image from the  camera
        # save the images for debugging, only if a folder was given
        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "head", color_image, depth_image)
        
        # 2. Get the object positions from the perception module
        obj_pos = self.perception_head.get_object_positions(color_image, 
                                                  depth_image)
        