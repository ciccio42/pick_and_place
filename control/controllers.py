"""Task-level controllers: the pick-and-place sequence for static scenes and for the conveyor belt."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from control.arm_controller import ArmController
from control.kinematics import Kinematics
from control.kinematics_utils import top_down_orientation
from env.sim import MIN_RANGE
from perception.cameras import HeadCamera, WristCamera

logger = logging.getLogger(__name__)

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class Controller():
    """Base controller: the parts shared by every level. Perception (head camera for the container and the objects,
    wrist camera for the grasp point), the arm, and the second half of a pick and place: lifting the held object
    (_lift) and putting it into the container (_place, with _release_point and _release_height). A subclass implements
    step(): StaticController for objects standing on the table (levels 1, 2), ConveyorController for objects moving
    on the conveyor (level 3)."""
    CONTAINER_FLOOR = 0.005               # m, the container's floor above the table (env/world.py: WALL)
    RELEASE_DROP = 0.015            # m, held object's bottom above the container's floor when released (a small drop)
    CONTAINER_WALL = 0.005                # m, the container's walls (env/world.py: WALL): its inner side is the
                                          # footprint's - 2 walls
    RIM_CLEARANCE = 0.01            # m, the gripper's body stays at least this far above the container's rim
    RELEASE_BELOW_RIM = 0.015       # m, at most this far below the rim is the object's bottom when released: in a deep
                                    # container (level 2) it is released high and drops; a low tray (level 1) is not
                                    # affected
    WALL_CLEARANCE = 0.01           # m, the open fingers stay at least this far from the container's inner walls
    WALL_BAND = 0.02                # m, what is in the container is measured this far inside its inner walls
                                    # (_measure_container)
    UNDER_OBJECT = 0.045            # m: what is in the container this close to the release point is under the held
                                    # object
                                    # (an object's radius, up to ~35 mm, + 10 mm)
    DEEP_CONTAINER = 0.07           # m, a container whose rim is higher than this above the table is a deep box
                                    # (level 2, ~0.11 m), not a tray (~0.04 m) (_release_point)
    SAME_SLOT = 0.005               # m, a release point this close to a slot used that slot (_release_point)
    OCCUPIED_ABOVE_FLOOR = 0.02     # m, a slot where the head camera measures this far above the container's floor
                                    # is occupied (_release_point)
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
        self.container_points = None                      # what is in the container, measured by the head camera before
                                                          # a place

        # perception: the head camera for the objects and the container, the wrist camera for the grasp point
        self.head_camera = HeadCamera(sim, 
                                              debug_dir=debug_dir)
        self.wrist_camera = WristCamera(sim, 
                                                debug_dir=debug_dir)
        self.arm = ArmController(sim, 
                                        Kinematics(sim.model))

    def localize(self) -> tuple[dict | None, list[dict]]:
        """Finds the container and the objects in the head camera's images. Returns (container blob, list of object
        blobs); each blob's "xyz" is its position in the base frame (see HeadCamera.localize_objects)."""
        result = self.head_camera.localize_objects()
        b = result["container"]
        logger.info(f"container at {None if b is None else b['xyz'].round(3)}; {len(result['objects'])} objects:")
        for o in result["objects"]:
            seen = "depth only" if o.get("source") == "depth" else f"hue {o['hue']:.2f}"
            logger.info(f"at {None if o['xyz'] is None else o['xyz'].round(3)}, {seen}, {o['area']} px")
        return result["container"], result["objects"]

    def step(self) -> bool:
        """One control step; returns False when there is nothing left to do. Implemented by the subclasses."""
        raise NotImplementedError

    def _release_point(self, table_z: float) -> np.ndarray:
        """Where to release the next object: one of a 3 x 3 grid of slots inside the container's footprint (the
        rectangle the container covers seen from above), close enough to the centre that the open fingers stay
        WALL_CLEARANCE from the inner walls (half the inner side - FINGER_HALF_SPAN - WALL_CLEARANCE: about 78 mm for the
        level 1 tray, about 20-25 mm for the narrow box of level 2).
        A deep container (rim more than DEEP_CONTAINER above table_z, the box of level 2) is narrow: its slots are a
        few cm apart, and the objects are stacked where what is already in it is lowest (the centre first, then the
        lowest slot, unmeasured slots first, then the farthest from the objects already released).
        A low container (the tray of levels 1 and 3): the centre first, then the free slot farthest from the objects
        already released, so the objects are spread out and one that topples hits nothing. A slot already used is
        never used again, whatever the head camera sees there (an object in it can be hidden by the arm: unseen is not
        empty); a slot where the head camera measures something higher than the container's floor
        (OCCUPIED_ABOVE_FLOOR, e.g. an object that rolled there) is skipped too. When no slot is left, the one where
        what is in the container is lowest (unmeasured slots last), then the farthest from the objects already
        released. If the container is only partly visible, the footprint is the visible part, and the slots stay in it,
        i.e. inside the container."""
        fp = self.container.get("footprint")
        if fp is None:
            return self.container["xyz"][:2]
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        reach = self.arm.FINGER_HALF_SPAN + self.WALL_CLEARANCE
        half = [max(0.0, side / 2 - self.CONTAINER_WALL - reach) for side in fp["size"]]
        slots = [fp["centre"] + i * half[0] * np.array([c, s]) + j * half[1] * np.array([-s, c])
                 for i in (0, -1, 1) for j in (0, -1, 1)]
        if fp["top"] - table_z > self.DEEP_CONTAINER:
            if not self.placed_xy:
                return slots[0]
            # an unmeasured slot counts as the lowest: in the box it is usually hidden behind a tall bottle standing
            # in front of it, i.e. free
            return min(slots, key=lambda p: (round(self._container_top_near(p, default=-np.inf), 2),
                                             -min(np.hypot(*(p - q)) for q in self.placed_xy)))
        if not self.placed_xy:
            return slots[0]                                       # the centre
        tops = [self._container_top_near(p, default=np.nan) for p in slots]
        floor = np.nanmin(tops) if not np.all(np.isnan(tops)) else np.nan  # the lowest measured: the container's floor
        free = [p for p, top in zip(slots, tops)
                if not any(np.hypot(*(p - q)) < self.SAME_SLOT for q in self.placed_xy)      # never used
                and not top > floor + self.OCCUPIED_ABOVE_FLOOR]                           # unmeasured (nan): free
        if free:        # spread out: the farthest from the objects already released (a toppling bottle hits nothing)
            return max(free, key=lambda p: min(np.hypot(*(p - q)) for q in self.placed_xy))
        # every slot used or occupied: the lowest measured (unmeasured last), then the farthest from the objects
        return min(zip(slots, tops), key=lambda st: (np.inf if np.isnan(st[1]) else round(st[1], 2),
                                                     -min(np.hypot(*(st[0] - q)) for q in self.placed_xy)))[0]

    def _release_height(self, xy: np.ndarray, table_z: float, payload_offset: float) -> float:
        """TCP height for the release, from the container's height (its rim, measured by the head camera):
            - the object's bottom RELEASE_DROP above the container's floor: floor + RELEASE_DROP + payload_offset;
            - but the gripper's body (BODY_ABOVE_TCP above the TCP) never below the rim + RIM_CLEARANCE: only the
              narrow fingers go into the container. A deep container (level 2) stops a low object's release higher, so
              it drops from a few cm; for a long object, or a low container (the level 1 tray), the first rule wins;
            - the object's bottom RELEASE_DROP above what is already in the container near the release point (within
              UNDER_OBJECT; measured by the head camera, see _measure_container): it lands on it instead of being pushed
              into it. The object hangs at least as low as the fingertips, so the fingers stay above it too. But the
              object's bottom never goes above the rim: when something already in the container stands higher (a bottle
              sticking out), the object is lowered onto it rather than dropped from above the rim, where it could
              bounce out of the container;
            - the object's bottom at most RELEASE_BELOW_RIM below the rim: in a deep container it is released higher and
              drops the rest, so that the gripper and the held object stay away from the walls and from what is
              already in the container. In the low tray of level 1 the floor is within that distance of the rim, so
              nothing changes there.
        payload_offset: how far the held object hangs below the TCP (grasp height - table)."""
        floor = table_z + self.CONTAINER_FLOOR
        fp = self.container.get("footprint")
        lowest = -np.inf if fp is None else fp["top"] + self.RIM_CLEARANCE - self.arm.BODY_ABOVE_TCP
        bottom = max(floor, self._container_top_near(xy, default=floor)) + self.RELEASE_DROP
        if fp is not None:
            # not deeper than RELEASE_BELOW_RIM under the rim: in a deep container the gripper and the held object stay
            # out of the way of the walls and of what is already in it, and the object drops the rest
            bottom = max(bottom, fp["top"] - self.RELEASE_BELOW_RIM)
            # never above the rim: dropped from there an object can bounce out of the container
            bottom = min(bottom, fp["top"])
        return max(bottom + payload_offset, lowest)

    def _measure_container(self) -> None:
        """Measures what is in the container now with the head camera (HeadCamera.container_contents): its points, for
        the carrying and release heights. Called after the grasp, when the arm is over the object, not over the
        container."""
        fp = self.container.get("footprint")
        # wall + WALL_BAND: the head camera sees the inner faces of the walls, which are not contents
        self.container_points = None if fp is None else \
            self.head_camera.container_contents(fp, wall=self.CONTAINER_WALL + self.WALL_BAND)

    def _container_top_near(self, xy: np.ndarray | None, default: float) -> float:
        """Height of what is in the container within UNDER_OBJECT of xy (anywhere in the container if xy is None): the
        98th percentile of the measured points' heights (a few noisy points do not set it); `default` if none."""
        if self.container_points is None or not len(self.container_points):
            return default
        p = self.container_points if xy is None else \
            self.container_points[np.hypot(*(self.container_points[:, :2] - xy).T) < self.UNDER_OBJECT]
        return float(np.percentile(p[:, 2], 98)) if len(p) >= 20 else default

    def _lift(self, support_z: float, grasp_R: np.ndarray, clear_z: float | None = None) -> float | None:
        """Phase 3 - Lift up, straight up, the object just grasped: it hangs (grasp height - support_z, the surface
        it stood on) below the TCP, and its bottom must clear the tallest objects and what is already in the container
        (where the arm cannot reach that high, lift_up goes as high as it can). Returns how far the object hangs
        below the TCP, or None if the lift failed (out of reach, or the object slipped out).
        clear_z: the height the object's bottom must clear (default: support_z + MAX_OBJECT_HEIGHT, i.e. the other
        objects on the table), plus LIFT_CLEARANCE."""
        arm = self.arm
        tcp, _ = arm.tcp()
        payload_offset = tcp[2] - support_z
        clear_z = support_z + self.MAX_OBJECT_HEIGHT if clear_z is None else clear_z
        lift_z = clear_z + self.LIFT_CLEARANCE + payload_offset
        self._measure_container()             # what is in the container now: a pile may stand higher than the tallest
                                              # object
        lift_z = max(lift_z, self._container_top_near(None, default=-np.inf) + self.LIFT_CLEARANCE + payload_offset)
        if not arm.lift_up([tcp[0], tcp[1], lift_z], grasp_R):
            logger.warning("lift failed (out of reach or object dropped)")
            return None
        tcp_z = arm.tcp()[0][2]
        logger.debug(f"lifted to z {tcp_z:.3f} m (object's bottom at about {tcp_z - payload_offset:.3f} m)")
        return payload_offset

    def _place(self, table_z: float, payload_offset: float, grasp_R: np.ndarray) -> bool:
        """Phase 4 - Place: over a free point of the container, the object's bottom just above the container's floor
        (table_z: the table the container stands on). Returns False if the container is out of reach (the object is
        still held)."""
        release_xy = self._release_point(table_z)
        release_z = self._release_height(release_xy, table_z, payload_offset)
        if not self.arm.place([release_xy[0], release_xy[1], release_z], grasp_R):
            logger.warning("place failed (container out of reach)")
            return False
        self.placed_xy.append(release_xy)
        return True


class StaticController(Controller):
    """Levels 1 and 2: the objects stand still on the table. Blocking, one object per step: the head camera
    localizes the container and the objects once, at the first step; every step then picks and places one object, the
    nearest to the container first (in the narrow box of level 2, the tallest first).
    """
    NARROW_CONTAINER = 0.20         # m, a container footprint narrower than this is the box of level 2 (~0.16 m; the
                                    # tray is ~0.26 m)

    def step(self) -> bool:
        """Handles one object per call, blocking: every motion advances the time until it is over.
        The first call localizes the container and the objects. Returns False when there is nothing left to do."""
        if self.step_count == 0:
            # first step: localize the container and the objects
            self.container, self.objects = self.localize()
            # nearest to the container first: the later, farther objects are carried over the ground the earlier ones
            # have left free. Objects without a 3D position cannot be reached.
            if self.container is not None and self.container["xyz"] is not None:
                self.objects = sorted((o for o in self.objects if o["xyz"] is not None),
                                      key=lambda o: np.hypot(*(o["xyz"][:2] - self.container["xyz"][:2])))
                fp = self.container.get("footprint")
                if fp is not None and max(fp["size"]) < self.NARROW_CONTAINER:
                    # narrow box (level 2): the tallest objects first, standing on its empty floor; the lower ones
                    # fit next to them or on top. A tall bottle released last, onto a crowded box, topples out
                    # (stable sort: nearest to the container first among equally tall objects)
                    self.objects.sort(key=lambda o: -round(o["z_top"] if o.get("z_top") is not None else o["xyz"][2],
                                                           2))
        self.step_count += 1

        if self.done or self.container is None or self.container["xyz"] is None or not self.objects:
            self.done = True
            return False
        self.pick_and_place(self.objects.pop(0))
        return not self.done            # False also when pick_and_place ended the scene (a missed grasp)

    def pick_and_place(self, obj: dict) -> bool:
        """The four phases for one object, blocking. Returns True if the object was released over the container."""
        x, y, z = obj["xyz"]
        bz = self.container["xyz"][2]                 # the container's height: the table's, if it cannot be measured
                                                      # near the object
        arm = self.arm
        # gripper pointing down, its x axis along the line base -> object (fingers closing across it)
        grasp_R = top_down_orientation(np.arctan2(y, x))

        # Phase 1 - Move towards the target object
        if not arm.move_towards([x, y, z+MIN_RANGE], grasp_R):
            return False
        
        # Phase 2 - Pre-grasp
        result = self.wrist_camera.localize_grasp_point(obj)
        if result is None:
            # not found by the wrist camera: the head camera's estimate of the top (centre, height, orientation)
            logger.warning("grasp refinement: the object was not found by the wrist camera, the head's estimate is used")
            xy = obj["xy_top"] if obj.get("xy_top") is not None else obj["xyz"][:2]
            top = obj["z_top"] if obj.get("z_top") is not None else z
            result = {"position": np.array([xy[0], xy[1], top]), "table_z": None, "yaw": obj.get("yaw_top")}
        
        # Phase 2.1 - Move towards the grasp point
        table_z = result["table_z"] if result["table_z"] is not None else bz   # measured around the object
        if result["yaw"] is not None:       # rectangular top (block): fingers parallel to its sides
            grasp_R = top_down_orientation(result["yaw"])
        if not arm.pre_grasp(result["position"], grasp_R, table_z=table_z):
            return False
        
        # Phase 2.2 - Grasp the object
        if not arm.grasp_object():
            # missed: first leave the object's surroundings, straight up, then end this scene (run returns, and
            # main.py goes on with the next scene)
            tcp, _ = arm.tcp()
            arm.lift_up([tcp[0], tcp[1], arm.TRAVEL_Z], grasp_R)
            logger.warning("grasp missed: ending the scene")
            self.done = True
            return False
        
        # Phase 3 - Lift up; if it fails (out of reach, object dropped), end the scene as for a missed grasp
        payload_offset = self._lift(table_z, grasp_R)
        if payload_offset is None:
            self.done = True
            return False

        # Phase 4 - Place; if the container is out of reach, end the scene
        if not self._place(table_z, payload_offset, grasp_R):
            self.done = True
            return False
        return True


class ConveyorController(Controller):
    """Level 3: the objects arrive on the conveyor, which moves them towards -y. Dynamic: every step starts with
    the head camera's perception (_perceive), which updates the tracks of the objects on the belt (where each one
    was, and when) and from them the belt's speed and height. Then:
        1. as soon as an object is localized, the arm moves towards it (_approach): over where the object will be,
           at a height that clears the tallest objects;
        2. the object picked is always the most downstream one on the belt (the first to arrive, the closest to
           the container and to the belt's end), among those that can still be reached;
        3. once the belt's speed is known the object is intercepted (_intercept): the open gripper goes down ahead
           of it, at its grasp height, the fingers on the two sides of its path, and closes when the object is
           between them; then it is lifted and placed into the container as in the static levels (Controller._lift,
           Controller._place). After the release the next step moves straight towards the next detected object.
    The perception goes on while the gripper waits ahead of the object, so the predicted crossing time is refined
    until the fingers close. With no object detected, the gripper waits (WAIT s per step) over the belt."""

    PICK_Y = (-0.30, 0.10)          # m, stretch of the belt (y) where objects are intercepted (reachable from above)
    STRAIGHT_SPEED = 0.2            # m/s, the arm's straight motions (faster than for the static levels)
    VIEW_Y = (-0.12, 0.36)          # m, stretch of the belt (y) where the head camera measures the objects well
    WAIT = 0.2                      # s, simulated time of a step that only waits
    MOVE_TIME = 1.0                 # s, a joint-space move over the object (ArmController.move_to's duration)
    DESCEND_TIME = 2.5              # s, from over the object down to the grasp pose (pre_grasp)
    GRASP_WAIT = 0.3                # s, the fingers settle on the object before the lift (the belt drags it)
    MATCH_DIST = 0.04               # m, an observation belongs to a track if this close to where the track predicts it
    MAX_HUE_DIFF = 0.05             # and of the same colour
    SPEED_SPAN = 0.5                # s, a track's observations must span this long to measure a speed from them
    IDLE_TIMEOUT = 30.0             # s without any object on the belt: the scene is over
    BELT_RING = (0.04, 0.065, 0.02) # m, the belt's height is measured beside an object: from, to (along x), within (y)
    FINGERTIP_ABOVE_BELT = 0.005    # m, the fingertips stay this far above the belt
    WAIT_ABOVE_TOP = 0.01           # m, the waiting fingertips are this far above the object's top
    REFINE_ABOVE_TOP = 0.14         # m, TCP over the object's top for the grasp refinement (camera ~0.1 m higher:
                                    # ~0.24 m from the top, beyond MIN_RANGE even if the head's top is 3-4 cm low)
    REFINE_TRIES = 2                # wrist camera measurements tried before falling back on the head's estimate
    HEAD_TOP_MARGIN = 0.03          # m, extra clearance over the head's top when the wrist did not measure it (the
                                    # head sees a tall object's top from afar and at an angle: up to ~3 cm low)
    HEAD_YAW_MIN_OBS = 3            # head measurements of the top's orientation needed for a preliminary one,
    HEAD_YAW_CONSISTENCY = 0.9      # and how consistent (mean resultant length of the doubled angles, 1: all equal)
    MIN_TOP_ABOVE_BELT = 0.01       # m, an object's top is at least this far above the belt,
    TOP_TOLERANCE = 0.03            # and at most MAX_OBJECT_HEIGHT + this
    READY_CLEARANCE = 0.03          # m, the fingertips are this far above the tallest objects when over the belt

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        """Faster straight motions (STRAIGHT_SPEED), no 180-degree flip of the gripper (the wrist camera stays
        upstream), and empty tracking state: the container is localized at the first steps."""
        super().__init__(sim, debug_dir)
        self.arm.STRAIGHT_SPEED = self.STRAIGHT_SPEED
        self.arm.ALLOW_FLIP = False      # keep the wrist camera upstream (GRASP_R)
        # no depth backup on the belt: the moving belt and the arm over it give depth-only groups that are not
        # objects (grasps on nothing); only the colour blobs are tracked and refined
        self.head_camera.DEPTH_BACKUP = False
        self.wrist_camera.DEPTH_BACKUP = False
        self.container: dict | None = None
        self.tracks: list[dict] = []        # {"hue", "obs": [(t, x, y, z_top)], "state": "on belt"|"picked"|"missed"}
        self.speed: float | None = None     # m/s, the belt's, towards -y
        self.belt_heights: list[float] = []         # m, the belt's height measured by the head camera
        self.wrist_belt_heights: list[float] = []   # and by the wrist camera
        self.last_seen = 0.0                # s, the last time an object was seen on the belt

    # ------------------------------------------------------------ perception and tracking
    def _perceive(self) -> None:
        """Head camera: the container (the first time it is seen whole), the objects on the belt (in VIEW_Y, not in the
        container), the belt's height beside them; every observation goes to its track, or starts a new one."""
        hp = self.head_camera
        t = self.sim.time
        # the container does not move: it is localized until it is found whole (with its footprint), then never again,
        # and the detections in it (its walls, the objects already placed) are discarded below (_in_container)
        known = self.container is not None and self.container.get("footprint") is not None
        result = hp.localize_objects(find_container=not known)
        if not known and result["container"] is not None:
            self.container = result["container"]
        detected = []                   # the objects on the belt in this image (debug images)
        for o in result["objects"]:
            if o.get("xy_top") is None or (o.get("source") == "depth" and not hp.DEPTH_BACKUP):
                continue        # without the support map, depth-only groups on the belt are the belt itself
            x, y = o["xy_top"]
            if not self.VIEW_Y[0] <= y <= self.VIEW_Y[1] or self._in_container(o["xy_top"]):
                continue
            belt_z = self._belt_z()
            if belt_z is not None and not (belt_z + self.MIN_TOP_ABOVE_BELT < o["z_top"]
                                           < belt_z + self.MAX_OBJECT_HEIGHT + self.TOP_TOLERANCE):
                continue        # not standing on the belt: e.g. an object in the container seen past the arm, whose
                                # depth pixels fall on the arm in front of it (top far too high, off the belt)
            belt = hp.surface_height(o["xy_top"], *self.BELT_RING[:2], side=self.BELT_RING[2])
            if belt is not None and belt < o["z_top"] - self.MIN_TOP_ABOVE_BELT:
                self.belt_heights.append(belt)      # higher: the ring hit the arm over the belt, not the belt
            self._add_observation(o.get("hue"), (t, x, y, o["z_top"]), o.get("yaw_top"))
            self.last_seen = t
            detected.append(o)
        if known and detected:
            hp.save_debug(detected)     # only the images with an object on the belt
        self._update_speed()

    def _in_container(self, xy: np.ndarray, margin: float = 0.03) -> bool:
        """True if xy (base frame) lies inside the container's footprint grown by `margin` (its walls, and the objects
        already placed in it, are seen by the head camera too)."""
        fp = None if self.container is None else self.container.get("footprint")
        if fp is None:
            return False
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        d = np.asarray(xy) - fp["centre"]
        local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        return bool(np.all(np.abs(local) < np.asarray(fp["size"]) / 2 + margin))

    def _add_observation(self, hue: float | None, ob: tuple[float, float, float, float],
                         yaw: float | None = None) -> None:
        """Adds ob = (t, x, y, z_top) to the track that predicts it best (same colour, within MATCH_DIST; until the
        speed is known, anywhere up to 15 cm downstream), or starts a new track. yaw: the top's orientation measured
        by the head camera (None: round, or not measured), kept for the preliminary orientation (_head_yaw)."""
        t, x, y, _ = ob
        best, best_d = None, np.inf
        for tr in self.tracks:
            if tr["state"] != "on belt":
                continue
            if hue is not None and tr["hue"] is not None and abs((hue - tr["hue"] + 0.5) % 1 - 0.5) > self.MAX_HUE_DIFF:
                continue
            tx, ty = self._position(tr, t)
            dy = ty - y                                  # how far downstream of the prediction
            slack = 0.15 if self.speed is None else 0.0
            if abs(x - tx) < self.MATCH_DIST and -self.MATCH_DIST < dy < self.MATCH_DIST + slack:
                d = np.hypot(x - tx, dy)
                if d < best_d:
                    best, best_d = tr, d
        if best is None:
            best = {"hue": hue, "obs": [], "head_yaws": [], "state": "on belt"}
            self.tracks.append(best)
        best["obs"].append(ob)
        best["head_yaws"].append(yaw)

    def _update_speed(self) -> None:
        """The belt's speed: one speed for all the objects (the belt moves them all alike), fitted to all the tracks
        observed for at least SPEED_SPAN, also those already picked: a least-squares line y = y0_k - v t with its
        own start y0_k for every track and a common slope v. Each track weighs with how long it was observed (the
        sum of (t - its mean t)^2), so the long, precise tracks set the speed, and a track that has just appeared
        (a few noisy positions over half a second) does not change it, as it did with a per-track estimate.
        Tracks that do not move (an object on the table, or in the container) are marked "still" and left out."""
        num = den = 0.0
        for tr in self.tracks:
            if tr["state"] == "still":
                continue
            o = np.array(tr["obs"])
            if o[-1, 0] - o[0, 0] < self.SPEED_SPAN:
                continue
            dt, dy = o[:, 0] - o[:, 0].mean(), o[:, 2] - o[:, 2].mean()
            if tr["state"] == "on belt" and -np.dot(dt, dy) / np.dot(dt, dt) < 0.005:
                tr["state"] = "still"
                continue
            num, den = num - np.dot(dt, dy), den + np.dot(dt, dt)
        if den > 0:
            self.speed = float(num / den)

    def _position(self, tr: dict, t: float) -> tuple[float, float]:
        """Where the track's object is at time t: (x, y). After the grasp refinement, from the wrist camera's
        measurement ("refined": (t, x, y, z_top)), moved at the belt's speed. Otherwise from the head camera's: x is
        the median of the observations; y moves at the belt's speed from the average of the observations brought to
        time t (or the last observation's y)."""
        if tr.get("refined") is not None and self.speed is not None:
            t0, x0, y0, _ = tr["refined"]
            return x0, y0 - self.speed * (t - t0)
        o = np.array(tr["obs"])
        x = float(np.median(o[:, 1]))
        if self.speed is None:
            return x, float(o[-1, 2])
        return x, float(np.mean(o[:, 2] - self.speed * (t - o[:, 0])))

    def _belt_z(self) -> float | None:
        """The belt's height: the median of the wrist camera's measurements (grasp refinement, around the object,
        from above), or, before the first one, of the head camera's (beside the objects, from afar)."""
        if self.wrist_belt_heights:
            return float(np.median(self.wrist_belt_heights))
        return float(np.median(self.belt_heights)) if self.belt_heights else None

    def _crossing_time(self, tr: dict, line: float) -> float:
        """When the track's object reaches y = line."""
        now = self.sim.time
        return now + (self._position(tr, now)[1] - line) / self.speed

    # ------------------------------------------------------------ control
    # the gripper's x axis towards +y, upstream: the fingers close across the belt (along x), on the two sides of
    # the objects' path, and the wrist camera (mounted on link6's +x side) is on the side the objects come from.
    # ArmController.ALLOW_FLIP is False (see __init__), so the IK does not turn it by 180 deg
    GRASP_R = top_down_orientation(np.pi / 2)

    def step(self) -> bool:
        """Perceives; moves towards the most downstream object, or intercepts it once its speed is known; with no
        object, waits WAIT s. Returns False when no object has been seen on the belt for IDLE_TIMEOUT s."""
        self._perceive()
        now = self.sim.time
        tr = self._next_target(now)
        if tr is not None:
            if self.speed is None or len(tr["obs"]) < 2 or self._belt_z() is None or self.container is None:
                self._approach(tr)          # localized, not yet measured: get closer, then perceive again
            else:
                self._intercept(tr)
            return not self.done
        if now - self.last_seen > self.IDLE_TIMEOUT:
            logger.info("no object on the belt any more: done")
            for tr in self.tracks:
                o = np.array(tr["obs"])
                logger.debug(f"track {tr['state']}: {len(o)} obs, t {o[0, 0]:.1f}-{o[-1, 0]:.1f} s, "
                      f"y {o[0, 2]:.2f} -> {o[-1, 2]:.2f}, x {np.median(o[:, 1]):.3f}")
            self.done = True
            return False
        self.sim.step(max(1, int(round(self.WAIT / self.sim.model.opt.timestep))))
        return True

    def _next_target(self, now: float) -> dict | None:
        """The most downstream object on the belt (lowest predicted y) that can still be reached: it must not get
        past PICK_Y[0] before the gripper gets down to it. Tracks that cannot be reached any more are "missed"."""
        best, best_y = None, np.inf
        for tr in self.tracks:
            if tr["state"] != "on belt":
                continue
            y = self._position(tr, now)[1]
            if self.speed is not None and y - self.speed * (self.MOVE_TIME + self.DESCEND_TIME) < self.PICK_Y[0]:
                tr["state"] = "missed"
                logger.info(f"object at x {self._position(tr, now)[0]:.3f}, y {y:.2f}: out of reach before the gripper "
                      f"gets there, missed")
                continue
            if y < best_y:
                best, best_y = tr, y
        return best

    def _hover_height(self) -> float:
        """TCP height over the belt: the fingertips READY_CLEARANCE over the tallest objects."""
        belt = self._belt_z()
        belt = self.container["xyz"][2] if belt is None and self.container is not None else (belt or 0.0)
        return belt + self.MAX_OBJECT_HEIGHT + self.READY_CLEARANCE + self.arm.FINGERTIP_BELOW_TCP

    def _intercept_y(self, tr: dict, lead: float) -> float:
        """Where (y) the object will be `lead` s from now, kept within PICK_Y (if it is still upstream of PICK_Y,
        the gripper waits for it at PICK_Y[1])."""
        y = self._position(tr, self.sim.time)[1] - (self.speed or 0.0) * lead
        return float(np.clip(y, *self.PICK_Y))

    def _top_z(self, tr: dict) -> float:
        """Height of the object's top: the wrist camera's after the refinement, otherwise the head's (median)."""
        if tr.get("refined") is not None:
            return tr["refined"][3]
        return float(np.median(np.array(tr["obs"])[:, 3]))

    def _refinement_height(self, tr: dict) -> float:
        """TCP height for the grasp refinement: REFINE_ABOVE_TOP over the object's top. The wrist camera is ~0.1 m
        above the TCP, so it is still beyond the depth camera's minimum range (MIN_RANGE) from the top; any higher,
        the gripper tilts more (over the belt ~1.5 deg per cm above ~0.10 m: joint5's limit), the wrist camera with
        it, and the object ends up at the image's border."""
        return self._top_z(tr) + self.REFINE_ABOVE_TOP

    def _approach(self, tr: dict) -> None:
        """Moves the open gripper over where the object will be after the move, at the grasp refinement height."""
        x, _ = self._position(tr, self.sim.time)
        y = self._intercept_y(tr, self.MOVE_TIME)
        logger.info(f"Approach: towards the object at x {x:.3f}, over y {y:.2f} (t {self.sim.time:.1f} s)")
        self.arm.move_towards(np.array([x, y, self._refinement_height(tr)]), self._grasp_rotation(tr))

    def _grasp_refinement(self, tr: dict) -> None:
        """Grasp refinement: the gripper over the object, at _refinement_height, the wrist camera localizes it
        (WristCamera.localize_grasp_point, as in the static levels): the centre of its top, its top's height
        and the belt's height around it. The object moves: the wrist camera is looked for it where the track
        predicts it now, and its measurement, with the time it was taken, replaces the head's (_position)."""
        arm = self.arm
        for attempt in range(self.REFINE_TRIES):
            # over where the object is (it has moved since the last try): the gripper follows it
            x, y = self._position(tr, self.sim.time)
            tcp, _ = arm.tcp()
            if np.hypot(tcp[0] - x, tcp[1] - y) > 0.03 or abs(tcp[2] - self._refinement_height(tr)) > 0.03:
                arm.move_towards(np.array([x, self._intercept_y(tr, self.MOVE_TIME), self._refinement_height(tr)]),
                                 self._grasp_rotation(tr))
            t = self.sim.time
            x, y = self._position(tr, t)
            result = self.wrist_camera.localize_grasp_point(
                {"hue": tr["hue"], "xyz": np.array([x, y, self._top_z(tr)])}, whole=True)
            if result is not None:
                break
            logger.debug(f"grasp refinement, try {attempt + 1}: not measured by the wrist camera")
        else:
            logger.warning("grasp refinement failed: the head's estimate is used, with HEAD_TOP_MARGIN more clearance")
            return
        p = result["position"]
        logger.info(f"grasp refinement: x {x:.3f} -> {p[0]:.3f}, y {y:.3f} -> {p[1]:.3f}, "
                    f"top z {self._top_z(tr):.3f} -> {p[2]:.3f}"
                    + ("" if result["table_z"] is None else f", belt z {result['table_z']:.3f}"))
        tr["refined"] = (t, float(p[0]), float(p[1]), float(p[2]))
        tr["yaw"] = result["yaw"]           # the top's longer side (a block); None for a round top
        head, wrist = self._head_yaw(tr), result["yaw"]
        if head is not None or wrist is not None:
            fmt = lambda a: "round" if a is None else f"{np.degrees(a) % 180:.0f} deg"
            logger.info(f"top's orientation: head {fmt(head)}, wrist {fmt(wrist)}")
        if result["table_z"] is not None:
            tr["belt_z"] = float(result["table_z"])
            self.wrist_belt_heights.append(float(result["table_z"]))

    @staticmethod
    def _head_yaw(tr: dict) -> float | None:
        """Preliminary orientation of the object's top from the head camera: the mean of its measurements, modulo
        180 deg (doubled angles), if most observations found a rectangular top, at least HEAD_YAW_MIN_OBS of them,
        and they agree (mean resultant length of the doubled angles at least HEAD_YAW_CONSISTENCY); otherwise None,
        i.e. round: a round top seen from afar and at an angle (a bottle's cap) can look rectangular, but its
        orientation then changes from one image to the next."""
        yaws = np.array([a for a in tr["head_yaws"] if a is not None])
        if len(yaws) < ConveyorController.HEAD_YAW_MIN_OBS or len(yaws) <= len(tr["head_yaws"]) / 2:
            return None
        c, s = np.mean(np.cos(2 * yaws)), np.mean(np.sin(2 * yaws))
        if np.hypot(c, s) < ConveyorController.HEAD_YAW_CONSISTENCY:
            return None
        return float(np.arctan2(s, c) / 2)

    def _grasp_rotation(self, tr: dict) -> np.ndarray:
        """The gripper's orientation for the object, as in the static levels: for a rectangular top (a block) the
        fingers parallel to its longer side, closing across the shorter one; otherwise GRASP_R (fingers closing
        across the belt). The top's orientation is the wrist camera's after the grasp refinement ("yaw", None for a
        round top), before it the head camera's preliminary one (_head_yaw), so that the gripper turns already
        while it approaches. Of yaw and yaw + 180 deg (the same grasp) the one with the gripper's x axis towards
        +y, so that the wrist camera stays upstream (ALLOW_FLIP is False)."""
        yaw = tr["yaw"] if "yaw" in tr else self._head_yaw(tr)
        if yaw is None:
            return self.GRASP_R
        if np.sin(yaw) < 0:
            yaw += np.pi
        return top_down_orientation(yaw)

    def _intercept(self, tr: dict) -> None:
        """Grasp refinement over the object (_grasp_refinement), then picks it on the belt and places it into the
        container.
        The gripper waits over the object's path, on the line the object reaches after the gripper gets there,
        its fingertips WAIT_ABOVE_TOP over the object's top (the object passes under them, whatever the gripper's
        orientation), and goes straight down onto the object timed to get to the grasp height when the object is
        under it; then the fingers close."""
        arm = self.arm
        # Phase 1 - Grasp refinement: from above the object, the wrist camera localizes it (and a block's sides)
        self._grasp_refinement(tr)
        R = self._grasp_rotation(tr)
        # Phase 2 - Move towards the object: over its path, ahead of it, the fingertips just over its top
        now = self.sim.time
        x, _ = self._position(tr, now)
        line = self._intercept_y(tr, self.DESCEND_TIME)
        z_top = self._top_z(tr)
        belt_z = tr.get("belt_z", self._belt_z())
        # without the wrist's measurement the top may be higher than the head's: the gripper's body (BODY_ABOVE_TCP)
        # and the waiting fingertips keep HEAD_TOP_MARGIN more from it
        margin = 0.0 if tr.get("refined") is not None else self.HEAD_TOP_MARGIN
        grasp_z = max(z_top + margin - arm.FINGER_CONTACT_ABOVE_TCP,
                      belt_z + self.FINGERTIP_ABOVE_BELT + arm.FINGERTIP_BELOW_TCP)
        wait_z = max(z_top + self.WAIT_ABOVE_TOP + margin + arm.FINGERTIP_BELOW_TCP, grasp_z)
        logger.info(f"Intercept: object at x {x:.3f}, top z {z_top:.3f}, on line y {line:.2f} at t "
              f"{self._crossing_time(tr, line):.1f} s (now {now:.1f} s, belt {1000 * self.speed:.0f} mm/s), "
              f"gripper yaw {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.0f} deg")
        tcp, _ = arm.tcp()
        cost = arm.GRASP_ORIENTATION_COST
        if not (arm.move_straight(np.array([x, line, tcp[2]]), R, orientation_cost=cost)
                and arm.move_straight(np.array([x, line, wait_z]), R, orientation_cost=cost)):
            logger.warning("grasp pose out of reach")
            tr["state"] = "missed"
            return
        # Phase 3 - Grasp: wait for the object under the gripper, still perceiving (the speed is refined); then go
        # down along with it: a straight line that moves downstream at the belt's speed while it descends, so the
        # object stays centred under the gripper all the way down (a vertical descent while the object moves on
        # would bring the upstream finger down onto it when the fingers close along the belt, e.g. a block whose
        # longer side is across the belt); close
        drop = max(arm.MIN_STRAIGHT_DURATION, (wait_z - grasp_z) / arm.STRAIGHT_SPEED)
        late = self.sim.time - self._crossing_time(tr, line)
        if late > 0:
            logger.warning(f"the gripper got over the line {late:.2f} s late")
        while True:
            t_drop = self._crossing_time(tr, line)
            if self.sim.time >= t_drop:
                break
            self.sim.step(max(1, int(round(min(self.WAIT, t_drop - self.sim.time) / self.sim.model.opt.timestep))))
            if t_drop - self.sim.time > self.WAIT:
                self._perceive()
        _, y_now = self._position(tr, self.sim.time)
        arm.move_straight(np.array([x, y_now - self.speed * drop, grasp_z]), R, orientation_cost=cost, duration=drop)
        if not arm.grasp_object(wait=self.GRASP_WAIT):
            logger.warning("grasp missed")
            tr["state"] = "missed"
            tcp, _ = arm.tcp()
            arm.lift_up([tcp[0], tcp[1], self._hover_height()], R)
            return
        tr["state"] = "picked"
        # Phase 4 - Lift up and place
        # nothing stands between the belt and the container: the bottom clears the belt and the container's rim
        fp = self.container.get("footprint")
        payload_offset = self._lift(belt_z, R, clear_z=max(belt_z, -np.inf if fp is None else fp["top"]))
        if payload_offset is None:
            return
        if not self._place(self.container["xyz"][2], payload_offset, R):
            self.done = True
        logger.info(f"placed at t {self.sim.time:.1f} s")
