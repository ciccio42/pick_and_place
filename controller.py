from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from utils.perception import HeadPerception, WristPerception
from utils.arm_controller import ArmController
from utils.kinematics import Kinematics
from utils.kinematics_utils import down_rotation
from env.sim import MIN_RANGE

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class Controller():
    BIN_FLOOR = 0.005               # m, the bin's floor above the table (env/world.py: WALL)
    RELEASE_DROP = 0.015            # m, held object's bottom above the bin's floor when released (a small drop)
    BIN_WALL = 0.005                # m, the bin's walls (env/world.py: WALL): its inner side is the footprint's - 2 walls
    RIM_CLEARANCE = 0.01            # m, the gripper's body stays at least this far above the bin's rim
    RELEASE_BELOW_RIM = 0.015       # m, at most this far below the rim is the object's bottom when released: in a deep
                                    # bin (level 2) it is released high and drops; a low tray (level 1) is not affected
    WALL_CLEARANCE = 0.01           # m, the open fingers stay at least this far from the bin's inner walls
    WALL_BAND = 0.02                # m, what is in the bin is measured this far inside its inner walls (_measure_bin)
    UNDER_OBJECT = 0.045            # m: what is in the bin this close to the release point is under the held object
                                    # (an object's radius, up to ~35 mm, + 10 mm)
    MAX_OBJECT_HEIGHT = 0.17        # m, the tallest objects (bottles) of the example scenes
    LIFT_CLEARANCE = 0.02           # m, lifted object's bottom above the tallest objects
    DEBUG_DIR: str | None = None    # debug: where to save the camera images when no debug_dir is passed (main.py)
    

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        """debug_dir: if given, the camera images the perception uses are saved there; None (default): DEBUG_DIR,
        which main.py sets with --save-images; if that is None too, nothing is saved."""
        debug_dir = debug_dir if debug_dir is not None else self.DEBUG_DIR
        self.sim = sim
        self.step_count = 0
        self.debug_dir = debug_dir
        self.done = False
        self.placed_xy: list[np.ndarray] = []      # where the objects have been released, to keep them apart
        self.bin_points = None                      # what is in the bin, measured by the head camera before a place

        # perception: the head camera for the objects and the bin, the wrist camera for the grasp point
        self.head_perception = HeadPerception(sim, debug_dir=debug_dir)
        self.wrist_perception = WristPerception(sim, debug_dir=debug_dir)
        self.controller = ArmController(sim, Kinematics(sim.model))

    def localize(self) -> tuple[dict | None, list[dict]]:
        """Finds the bin and the objects in the head camera's images. Returns (bin blob, list of object blobs);
        each blob's "xyz" is its position in the base frame (see HeadPerception.localize_objects)."""
        result = self.head_perception.localize_objects()
        b = result["bin"]
        print(f"bin at {None if b is None else b['xyz'].round(3)};\n {len(result['objects'])} objects:")
        for o in result["objects"]:
            seen = "depth only" if o.get("source") == "depth" else f"hue {o['hue']:.2f}"
            print(f"   at {None if o['xyz'] is None else o['xyz'].round(3)}, {seen}, {o['area']} px")
        return result["bin"], result["objects"]

    def step(self) -> bool:
        """Handles one object per call, blocking: every motion advances the time until it is over.
        The first call localizes the bin and the objects. Returns False when there is nothing left to do."""
        if self.step_count == 0:
            # first step: localize the bin and the objects
            self.bin, self.objects = self.localize()
            # nearest to the bin first: the later, farther objects are carried over the ground the earlier ones
            # have left free. Objects without a 3D position cannot be reached.
            if self.bin is not None and self.bin["xyz"] is not None:
                self.objects = sorted((o for o in self.objects if o["xyz"] is not None),
                                      key=lambda o: np.hypot(*(o["xyz"][:2] - self.bin["xyz"][:2])))
        self.step_count += 1

        if self.done or self.bin is None or self.bin["xyz"] is None or not self.objects:
            self.done = True
            return False
        self.pick_and_place(self.objects.pop(0))
        return not self.done            # False also when pick_and_place ended the scene (a missed grasp)

    def _release_point(self) -> np.ndarray:
        """Where to release the next object: a 3 x 3 grid of points inside the bin's footprint (the rectangle the bin
        covers seen from above, close enough to the centre that the open fingers stay WALL_CLEARANCE from the inner
        walls: half the inner side - FINGER_HALF_SPAN - WALL_CLEARANCE; about 78 mm for the level 1 tray, about
        20-25 mm for the narrow box of level 2), and of these the one farthest from the objects
        already released... precisely: the point where what is already in the bin under the object is lowest (the
        centre when the bin is empty); between points equally low (to the cm), the farthest from the objects already
        released. Objects released apart do not land on each other, and the fingers going down do
        not touch them. If the bin is only partly visible, the footprint is the visible part, and the points stay in
        it, i.e. inside the bin."""
        fp = self.bin.get("footprint")
        if fp is None:
            return self.bin["xyz"][:2]
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        reach = self.controller.FINGER_HALF_SPAN + self.WALL_CLEARANCE
        half = [max(0.0, side / 2 - self.BIN_WALL - reach) for side in fp["size"]]
        slots = [fp["centre"] + i * half[0] * np.array([c, s]) + j * half[1] * np.array([-s, c])
                 for i in (0, -1, 1) for j in (0, -1, 1)]
        if not self.placed_xy:
            return slots[0]
        # lowest first: what is under the object there (a tall object already standing in the bin would make it
        # drop from above the rim and bounce out); then farthest from the objects already released
        return min(slots, key=lambda p: (round(self._bin_top_near(p, default=-np.inf), 2),
                                         -min(np.hypot(*(p - q)) for q in self.placed_xy)))

    def _release_height(self, xy: np.ndarray, table_z: float, hanging: float) -> float:
        """TCP height for the release, from the bin's height (its rim, measured by the head camera):
            - the object's bottom RELEASE_DROP above the bin's floor: floor + RELEASE_DROP + hanging;
            - but the gripper's body (BODY_ABOVE_TCP above the TCP) never below the rim + RIM_CLEARANCE: only the
              narrow fingers go into the bin. A deep bin (level 2) stops a low object's release higher, so it drops
              from a few cm; for a long object, or a low bin (the level 1 tray), the first rule wins;
            - the object's bottom RELEASE_DROP above what is already in the bin near the release point (within
              UNDER_OBJECT; measured by the head camera, see _measure_bin): it lands on it instead of being pushed
              into it. The object hangs at least as low as the fingertips, so the fingers stay above it too. But the
              object's bottom never goes above the rim: when something already in the bin stands higher (a bottle
              sticking out), the object is lowered onto it rather than dropped from above the rim, where it could
              bounce out of the bin;
            - the object's bottom at most RELEASE_BELOW_RIM below the rim: in a deep bin it is released higher and
              drops the rest, so that the gripper and the held object stay away from the walls and from what is
              already in the bin. In the low tray of level 1 the floor is within that distance of the rim, so
              nothing changes there.
        hanging: how far the held object hangs below the TCP (grasp height - table)."""
        floor = table_z + self.BIN_FLOOR
        fp = self.bin.get("footprint")
        lowest = -np.inf if fp is None else fp["top"] + self.RIM_CLEARANCE - self.controller.BODY_ABOVE_TCP
        bottom = max(floor, self._bin_top_near(xy, default=floor)) + self.RELEASE_DROP
        if fp is not None:
            # not deeper than RELEASE_BELOW_RIM under the rim: in a deep bin the gripper and the held object stay
            # out of the way of the walls and of what is already in it, and the object drops the rest
            bottom = max(bottom, fp["top"] - self.RELEASE_BELOW_RIM)
            # never above the rim: dropped from there an object can bounce out of the bin
            bottom = min(bottom, fp["top"])
        return max(bottom + hanging, lowest)

    def _measure_bin(self) -> None:
        """Measures what is in the bin now with the head camera (HeadPerception.bin_contents): its points, for the
        carrying and release heights. Called after the grasp, when the arm is over the object, not over the bin."""
        fp = self.bin.get("footprint")
        # wall + WALL_BAND: the head camera sees the inner faces of the walls, which are not contents
        self.bin_points = None if fp is None else self.head_perception.bin_contents(fp, wall=self.BIN_WALL + self.WALL_BAND)

    def _bin_top_near(self, xy: np.ndarray | None, default: float) -> float:
        """Height of what is in the bin within UNDER_OBJECT of xy (anywhere in the bin if xy is None): the 98th
        percentile of the measured points' heights (a few noisy points do not set it); `default` if none."""
        if self.bin_points is None or not len(self.bin_points):
            return default
        p = self.bin_points if xy is None else \
            self.bin_points[np.hypot(*(self.bin_points[:, :2] - xy).T) < self.UNDER_OBJECT]
        return float(np.percentile(p[:, 2], 98)) if len(p) >= 20 else default

    def pick_and_place(self, obj: dict) -> bool:
        """The four phases for one object, blocking. Returns True if the object was released over the bin."""
        x, y, z = obj["xyz"]
        bz = self.bin["xyz"][2]                 # the bin's height: the table's, if it cannot be measured near the object
        arm = self.controller
        # gripper pointing down, its x axis along the line base -> object (fingers closing across it)
        grasp_R = down_rotation(np.arctan2(y, x))

        # Phase 1 - Move towards the target object
        if not arm.move_towards([x, y, z+MIN_RANGE], grasp_R):
            return False
        
        # Phase 2 - Pre-grasp
        result = self.wrist_perception.localize_grasp_point(obj)
        
        # Phase 2.1 - Move towards the grasp point
        table_z = result["table_z"] if result["table_z"] is not None else bz   # measured around the object
        if result["yaw"] is not None:       # rectangular top (block): fingers parallel to its sides
            grasp_R = down_rotation(result["yaw"])
        if not arm.pre_grasp(result["position"], grasp_R, table_z=table_z):
            return False
        
        # Phase 2.2 - Grasp the object
        if not arm.grasp_object():
            # missed: first leave the object's surroundings, straight up, then end this scene (run returns, and
            # main.py goes on with the next scene)
            tcp, _ = arm.tcp()
            arm.lift_up([tcp[0], tcp[1], arm.TRAVEL_Z], grasp_R)
            print("   grasp missed: ending the scene")
            self.done = True
            return False
        
        # Phase 3 - Lift up, straight up: the object hangs (grasp height - table) below the TCP, and its bottom must
        # clear the tallest objects (where the arm cannot reach that high, lift_up goes as high as it can)
        tcp, _ = arm.tcp()
        hanging = tcp[2] - table_z
        lift_z = table_z + self.MAX_OBJECT_HEIGHT + self.LIFT_CLEARANCE + hanging
        self._measure_bin()             # what is in the bin now: a pile may stand higher than the tallest object
        lift_z = max(lift_z, self._bin_top_near(None, default=-np.inf) + self.LIFT_CLEARANCE + hanging)
        if not arm.lift_up([tcp[0], tcp[1], lift_z], grasp_R):
            # out of reach, or the object slipped out: as for a missed grasp, end the scene
            print("   lift failed (out of reach or object dropped): ending the scene")
            self.done = True
            return False
        print(f"   lifted to z {arm.tcp()[0][2]:.3f} m (object's bottom at about {arm.tcp()[0][2] - hanging:.3f} m)")
        
        # Phase 4 - Place: over a free point of the bin, the object's bottom just above the bin's floor
        release_xy = self._release_point()
        release_z = self._release_height(release_xy, table_z, hanging)
        if not arm.place([release_xy[0], release_xy[1], release_z], grasp_R):
            print("   place failed (bin out of reach): ending the scene")
            self.done = True
            return False
        self.placed_xy.append(release_xy)
        return True
        
    