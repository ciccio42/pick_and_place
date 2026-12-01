"""The perception: from a camera's colour and depth images to the container, the objects and the grasp points, in 3D.

    Camera          a camera of the cell: reads its images, aligns depth to colour, locates blobs in 3D
    HeadCamera      the fixed head camera: the container and the objects (once at the start, or at every step on
                    the conveyor)
    WristCamera     the eye-in-hand camera, moving with the arm: the grasp point of one object, from above it

Their stateless building blocks are in perception/vision_utils.py."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from perception.vision_utils import (MIN_AREA, align_depth_to_color, blob_from_mask, camera_pose, circle_fit, deproject,
                                    draw_blobs, find_blobs, hsv_mask, hue_distance, min_area_rectangle,
                                    save_debug_images, top_orientation)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim

Pose = tuple[np.ndarray, np.ndarray]    # (R, t): a camera's rotation and position in the base frame


class Camera():
    """One camera of the scene ("head" or "wrist"): reads its images, aligns the depth to the colour image and
    locates blobs in 3D, in the base frame. The subclasses add what is specific to each camera."""

    CAMERA: str = ""                    # set by the subclasses

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        """sim: the scene (images, intrinsics, and the arm's pose for the wrist camera).
        debug_dir: if given, the images are saved there; None (default) saves nothing."""
        self.sim = sim
        self.K_depth = sim.intrinsics("depth")
        self.K_color = sim.intrinsics("color")
        self.debug_dir = debug_dir
        self.n_captures = 0

    def capture(self) -> tuple[np.ndarray, np.ndarray, Pose]:
        """Reads the camera's images now. Returns (colour image, depth aligned to it, camera pose): depth[v, u] belongs
        to color[v, u]; the pose is computed now, so for the wrist it follows the arm."""
        color = self.sim.color(self.CAMERA)
        self.raw_depth = self.sim.depth(self.CAMERA)        # its full field of view, wider than the colour image's
        depth = align_depth_to_color(self.raw_depth, self.K_depth, self.K_color, color.shape[:2])
        self.last_depth, self.last_pose = depth, camera_pose(self.sim, self.CAMERA)   # for later measurements
        self.last_color = color
        self.n_captures += 1
        return color, depth, camera_pose(self.sim, self.CAMERA)

    def save_debug(self, objects: list[dict] | None = None, container_blob: dict | None = None,
                   suffix: str = "blobs") -> None:
        """Debug: saves the last captured images (<camera>_<n>_color.png, _depth.png) and, if objects or container_blob
        are given, the colour image with them drawn on it (<camera>_<n>_<suffix>.png). Nothing without debug_dir.
        Called only when something was detected: the images without detections are not saved."""
        if self.debug_dir is None:
            return
        prefix = f"{self.CAMERA}_{self.n_captures - 1}"
        save_debug_images(self.debug_dir, prefix, self.last_color, self.last_depth)
        if objects or container_blob is not None:
            save_debug_images(self.debug_dir, f"{prefix}_{suffix}",
                              draw_blobs(self.last_color, {"container": container_blob, "objects": objects or []}))

    def _locate(self, blob: dict, depth: np.ndarray, pose: Pose | None = None) -> dict:
        """Adds the blob's 3D position: the centroid pixel's ray, at the median depth of the blob's valid pixels.
        valid_px: pixels with a depth; xyz_cam: in the camera's optical frame; xyz: in the base frame (None without a
        pose). It is a point on the visible surface, not the object's centre."""
        valid = blob["mask"] & (depth > 0)
        blob["valid_px"] = int(valid.sum())
        if blob["valid_px"] == 0:
            blob["xyz_cam"] = blob["xyz"] = None
            return blob
        u, v = blob["centroid"]
        blob["xyz_cam"] = deproject(u, v, float(np.median(depth[valid])), self.K_color)
        blob["xyz"] = None if pose is None else pose[0] @ blob["xyz_cam"] + pose[1]
        return blob

    def _points(self, blob: dict, depth: np.ndarray, pose: Pose) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """3D points (N, 3), base frame, of the blob's pixels that have a depth, and those pixels' (v, u)."""
        v, u = np.nonzero(blob["mask"] & (depth > 0))
        return deproject(u, v, depth[v, u], self.K_color, pose), (v, u)


class HeadCamera(Camera):
    """The egocentric camera, fixed beside the arm: sees the whole table. Finds the container and the objects."""

    CAMERA = "head"
    # merging the pieces of the container (see _merge_into_container)
    CONTAINER_MAX_GAP_PX = 40          # px, in the image
    CONTAINER_MAX_DIST_M = 0.2         # m, in 3D: the container is at most 0.26 m wide and at the start no object is
                                       # over it
    CONTAINER_MAX_HUE_DIFF = 0.04
    # splitting overlapping objects of one colour (see _split_by_depth)
    SPLIT_CELL_M = 0.005         # m, side of the top-down grid
    SPLIT_CLOSE_CELLS = 1        # cells: closing that bridges the depth noise inside one object
    # objects found in the depth image (see _depth_objects): outside the colour image, and, with DEPTH_BACKUP, those
    # the colour filter missed anywhere (unsaturated, in a deep shadow, with highlights)
    DEPTH_BACKUP = True          # False: only outside the colour image, heights above the table (no support map)
    DEPTH_HEIGHT = (0.015, 0.25) # m above the supporting surface: an object's points (lower: the surface; higher: arm)
    SUPPORT_CELL = 0.01          # m, cell of the top-down height map of the supporting surfaces (_support_height)
    SUPPORT_WINDOW = 0.09        # m: wider than any object, narrower than the belt: the opening removes the objects
                                 # and keeps the table and the belt
    ARM_CLEARANCE = 0.08         # m, points this close to a segment between the arm's links are the arm
    ARM_BODIES = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8", "d435")
    DEPTH_BASE_CLEAR = 0.15      # m, points closer than this to the robot's base (x, y) belong to the arm
    DEPTH_MIN_PX = 100           # pixels: smaller groups are noise
    DEPTH_SAME_OBJECT = 0.05     # m: a group this close to an object found in colour is that object's part
    DEPTH_CONTAINER_WALL_DIST = 0.22   # m from the container's centre, and
    DEPTH_CONTAINER_RIM_TOL = 0.015    # m from its rim height: a group there is a piece of the container's wall
    TOP_BAND = 0.01              # m, an object's top surface: its points within this of its highest one (_top)
    YAW_BAND = 0.005             # m, the flat top used for its orientation (as WristCamera.TOP_TOL)
    YAW_MIN_PX = 20              # points needed for it
    ROUND_RATIO = 1.15           # as WristCamera's: a top whose bounding rectangles vary less is round

    def localize_objects(self, find_container: bool = True) -> dict:
        """Finds the container and the objects with an HSV filter: the largest saturated blob is the container, the
        others are objects. Returns {"container": blob or None, "objects": [blob, ...]}; see find_blobs and _locate for
        a blob's fields ("xyz": a point of its visible surface, base frame). The container also has "footprint": the
        rectangle it covers seen from above, {"centre": (x, y), "yaw": rad, "size": (along yaw, across), "top": rim
        height} in m, or None. The objects the colour filter did not find, seen by the depth camera only, are added at
        the end of the list (see _depth_objects): they have "source": "depth" and "hue": None.
        find_container: False when the container is already known (it does not move): every blob is then returned as
        an object ("container": None), and the caller discards those in the container. Looking for it again would not
        be safe: when the arm hides part of the container, a large object near the camera (a tall bottle) can be the
        largest blob."""
        color, depth, pose = self.capture()
        blobs = [self._locate(b, depth, pose) for b in find_blobs(color)]
        container_blob, objects = None, []
        if not find_container:                # the container is known: every blob is a candidate object
            objects = blobs
        elif blobs:                     # largest blob = container, plus the pieces of it that the filter split off
            container_blob, objects = self._merge_into_container(blobs[0], blobs[1:])
            container_blob = self._locate(container_blob, depth, pose)
        # objects of the same colour that overlap in the image: separate them in 3D
        objects = [self._locate(p, depth, pose) for o in objects for p in self._split_by_depth(o, depth, pose)]
        for o in objects:
            self._top(o, depth, pose)
        if container_blob is not None and container_blob["valid_px"] >= MIN_AREA:
            # the container seen from above: minimum-area rectangle of its 3D points (rim and floor). Its centre is
            # within a few mm of the container's, while the blob's centre pixel is not (perspective, parts hidden by the
            # arm).
            # If the container is partly out of the colour image, the rectangle covers only the visible part, which is
            # still inside the container.
            pts, _ = self._points(container_blob, depth, pose)
            centre, yaw, size = min_area_rectangle(pts[:, :2])
            container_blob["footprint"] = {"centre": centre, "yaw": yaw, "size": size,
                                           "top": float(np.percentile(pts[:, 2], 95))}
        elif container_blob is not None:
            container_blob["footprint"] = None
        if find_container and (container_blob is not None or objects):
            # the caller saves the images itself when it does not look for the container (it knows which are detections)
            self.save_debug(objects, container_blob)
        # objects that only the depth camera sees: outside the colour image, or missed by the colour filter
        objects += self._depth_objects(pose, container_blob, objects)
        return {"container": container_blob, "objects": objects}

    def _top(self, blob: dict, depth: np.ndarray, pose: Pose) -> dict:
        """Adds the blob's top: "z_top", the robust highest point (95th percentile of its points' heights), and
        "xy_top", the median (x, y) of its points within TOP_BAND of it, i.e. the centre of the visible top surface.
        "xyz" is a point of the side facing the camera, a few cm off the object's axis; "xy_top" is closer to it.
        Both None if the blob has fewer than MIN_AREA points with a depth."""
        return self._top_from_points(blob, self._points(blob, depth, pose)[0])

    def _top_from_points(self, blob: dict, pts: np.ndarray) -> dict:
        """Adds "z_top", "xy_top" and "yaw_top" (see _top) computed from the blob's 3D points (N, 3), base frame."""
        if len(pts) < MIN_AREA:
            blob["z_top"] = blob["xy_top"] = blob["yaw_top"] = None
            return blob
        blob["z_top"] = float(np.percentile(pts[:, 2], 95))
        blob["xy_top"] = np.median(pts[pts[:, 2] > blob["z_top"] - self.TOP_BAND][:, :2], axis=0)
        # a preliminary orientation of the top (a block's longer side), as the wrist camera measures it; from afar
        # and at an angle it is rough: the wrist camera's grasp refinement confirms or corrects it
        flat = pts[np.abs(pts[:, 2] - blob["z_top"]) < self.YAW_BAND][:, :2]
        blob["yaw_top"] = top_orientation(flat, self.ROUND_RATIO)[0] if len(flat) >= self.YAW_MIN_PX else None
        return blob

    def surface_height(self, xy: np.ndarray, inner: float, outer: float, side: float | None = None) -> float | None:
        """Height of the surface around xy in the last captured depth image: the median height of the points
        between `inner` and `outer` m from xy along x (and, if `side` is given, within `side` of it along y), e.g. the
        belt next to an object on it. None if fewer than MIN_AREA points."""
        v, u = np.nonzero(self.last_depth > 0)
        pts = deproject(u, v, self.last_depth[v, u], self.K_color, self.last_pose)
        d = np.abs(pts[:, 0] - xy[0])
        sel = (d > inner) & (d < outer)
        if side is not None:
            sel &= np.abs(pts[:, 1] - xy[1]) < side
        return float(np.median(pts[sel, 2])) if sel.sum() >= MIN_AREA else None

    def container_contents(self, footprint: dict, wall: float = 0.005, max_height: float = 0.12) -> np.ndarray:
        """What is in the container now: the 3D points (N, 3), base frame, of a fresh depth image of the head camera
        that fall inside the container's footprint, `wall` inside its outer edges (so not on its walls), and below
        max_height above the container's rim (higher points are the arm, if it is over the container). Its floor and
        whatever stands on it."""
        self.capture()
        depth, Kd = self.raw_depth, self.K_depth
        pose = camera_pose(self.sim, self.CAMERA)
        v, u = np.nonzero(depth > 0)
        pts = deproject(u, v, depth[v, u], Kd, pose)
        c, s = np.cos(footprint["yaw"]), np.sin(footprint["yaw"])
        rel = pts[:, :2] - footprint["centre"]
        along, across = rel @ [c, s], rel @ [-s, c]
        inside = ((np.abs(along) < footprint["size"][0] / 2 - wall) & (np.abs(across) < footprint["size"][1] / 2 - wall)
                  & (pts[:, 2] < footprint["top"] + max_height))
        return pts[inside]

    def _arm_points(self, pts: np.ndarray) -> np.ndarray:
        """Boolean mask of the points (N, 3), base frame, that belong to the arm: within ARM_CLEARANCE of a segment
        between consecutive bodies of the arm (ARM_BODIES; their positions are the robot's own state, from its joint
        angles, not a measurement of the scene)."""
        joints = np.array([self.sim.data.body(b).xpos for b in self.ARM_BODIES])
        near = np.zeros(len(pts), bool)
        for a, b in zip(joints[:-1], joints[1:]):
            ab = b - a
            t = np.clip((pts - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0)
            near |= np.linalg.norm(pts - (a + t[:, None] * ab), axis=1) < self.ARM_CLEARANCE
        return near

    def _support_height(self, pts: np.ndarray, table_z: float) -> np.ndarray:
        """Height of the supporting surface (table, belt, container's floor) under each point (N, 3), base frame.
        Top-down height map (SUPPORT_CELL; per cell the lowest point), then a grey-scale opening over SUPPORT_WINDOW:
        the minimum over the window removes whatever is narrower than it (the objects, the container's thin walls),
        the maximum restores the wider surfaces (the table, the belt raised over it). Cells without points do not
        count; where nothing is known, table_z."""
        cell = self.SUPPORT_CELL
        surface = pts[pts[:, 2] < table_z + self.DEPTH_HEIGHT[1]]
        if not len(surface):
            return np.full(len(pts), table_z)
        lo = surface[:, :2].min(axis=0)
        ij = np.floor((surface[:, :2] - lo) / cell).astype(int)
        grid = np.full(ij.max(axis=0) + 1, np.inf)
        np.minimum.at(grid, (ij[:, 0], ij[:, 1]), surface[:, 2])
        k = int(round(self.SUPPORT_WINDOW / cell)) | 1
        eroded = ndimage.minimum_filter(grid, size=k, mode="nearest")
        eroded[np.isinf(eroded)] = -np.inf
        support = ndimage.maximum_filter(eroded, size=k, mode="nearest")
        support[~np.isfinite(support)] = table_z
        q = np.floor((pts[:, :2] - lo) / cell).astype(int)
        inside = np.all((q >= 0) & (q < grid.shape), axis=1)
        out = np.full(len(pts), table_z)
        out[inside] = support[q[inside, 0], q[inside, 1]]
        return out

    def _depth_objects(self, pose: Pose, container_blob: dict | None, objects: list[dict]) -> list[dict]:
        """Objects found in the depth image: the points DEPTH_HEIGHT above their supporting surface, not on the arm
        nor at its base, grouped into connected regions of the depth image. With DEPTH_BACKUP the whole image is
        searched, the heights being above the local surface (_support_height: the table, or the belt on the
        conveyor), so that the depth backs up the colour filter: an object it missed (unsaturated, dark, with
        highlights) is found here. Without it, only the pixels outside the colour image (the depth camera's field of
        view is wider) above the table's height (the median of the points around the overall median height).
        A group is dropped if it is a piece of an object already found in colour (within DEPTH_SAME_OBJECT), a piece of
        the container (inside its footprint, or at its rim's height near it), or smaller than DEPTH_MIN_PX. The others
        are returned as object blobs with "source": "depth", "hue": None, "xyz" (median of the group's points), "z_top",
        "xy_top", "yaw_top" (see _top), "area", "valid_px"."""
        depth, Kd, Kc = self.raw_depth, self.K_depth, self.K_color
        h, w = depth.shape
        valid = depth > 0
        vv, uu = np.nonzero(valid)
        pts = deproject(uu, vv, depth[vv, uu], Kd, pose)
        z = pts[:, 2]
        table_z = float(np.median(z[np.abs(z - np.median(z)) < 0.05]))
        candidate = (np.hypot(pts[:, 0], pts[:, 1]) > self.DEPTH_BASE_CLEAR) & ~self._arm_points(pts)
        if self.DEPTH_BACKUP:
            height = z - table_z
            height[candidate] = z[candidate] - self._support_height(pts[candidate], table_z)
        else:
            height = z - table_z
            uc = (uu - Kd[0, 2]) / Kd[0, 0] * Kc[0, 0] + Kc[0, 2]
            vc = (vv - Kd[1, 2]) / Kd[1, 1] * Kc[1, 1] + Kc[1, 2]
            candidate &= ~((uc >= -0.5) & (uc <= w - 0.5) & (vc >= -0.5) & (vc <= h - 0.5))
        candidate &= (height > self.DEPTH_HEIGHT[0]) & (height < self.DEPTH_HEIGHT[1])
        image = np.zeros((h, w), bool)
        image[vv[candidate], uu[candidate]] = True
        points = np.zeros((h, w, 3))
        points[vv, uu] = pts
        labels, n = ndimage.label(ndimage.binary_opening(image, iterations=2))
        known = [o[key][:2] for o in objects for key in ("xyz", "xy_top") if o.get(key) is not None]
        fp = None if container_blob is None else container_blob.get("footprint")
        found = []
        for k in range(1, n + 1):
            m = labels == k
            if m.sum() < self.DEPTH_MIN_PX:
                continue
            p = points[m]
            xy, top = np.median(p[:, :2], axis=0), float(np.percentile(p[:, 2], 95))
            if any(np.hypot(*(xy - q)) < self.DEPTH_SAME_OBJECT for q in known):
                continue
            if fp is not None and (self._in_footprint(xy, fp, margin=0.03)
                                   or (np.hypot(*(xy - fp["centre"])) < self.DEPTH_CONTAINER_WALL_DIST
                                       and abs(top - fp["top"]) < self.DEPTH_CONTAINER_RIM_TOL)):
                continue
            blob = {"source": "depth", "hue": None, "rgb": None, "area": int(m.sum()), "valid_px": int(m.sum()),
                    "xyz": np.array([xy[0], xy[1], float(np.median(p[:, 2]))]),
                    "mask": np.zeros(self.last_color.shape[:2], bool), "centroid": None, "bbox": None}
            found.append(self._top_from_points(blob, p))
            known.append(xy)
        return found

    @staticmethod
    def _in_footprint(xy: np.ndarray, fp: dict, margin: float = 0.0) -> bool:
        """True if xy lies inside the container's footprint (see localize_objects) grown by `margin`."""
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        d = np.asarray(xy) - fp["centre"]
        local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        return bool(np.all(np.abs(local) < np.asarray(fp["size"]) / 2 + margin))

    def _merge_into_container(self, container_blob: dict, others: list[dict]) -> tuple[dict, list[dict]]:
        """Moves into the container the blobs of its hue that are pieces of it, cut off by the robot, a shadow or the
        image border: those within CONTAINER_MAX_GAP_PX of it in the image, or (when both have a 3D position) within
        CONTAINER_MAX_DIST_M of it. Returns (container blob, remaining blobs)."""
        gap = ndimage.distance_transform_edt(~container_blob["mask"])
        mask, keep = container_blob["mask"].copy(), []
        for b in others:
            p, q = b.get("xyz_cam"), container_blob.get("xyz_cam")
            near_px = gap[b["mask"]].min() < self.CONTAINER_MAX_GAP_PX
            near_m = p is not None and q is not None and np.linalg.norm(p - q) < self.CONTAINER_MAX_DIST_M
            if hue_distance(b["hue"], container_blob["hue"]) < self.CONTAINER_MAX_HUE_DIFF and (near_px or near_m):
                mask |= b["mask"]
            else:
                keep.append(b)
        return blob_from_mask(mask, container_blob), keep

    def _split_by_depth(self, blob: dict, depth: np.ndarray, pose: Pose) -> list[dict]:
        """Splits a blob that covers several objects of the same colour, one in front of the other in the image.
        Objects stand apart on the table, so seen from above (x, y in the base frame) their points form separate
        groups, while one object (a cup's front rim and inner back wall included) stays one group. The blob's valid
        pixels are projected on a top-down grid, the grid is closed (noise) and labelled; every group with at least
        MIN_AREA pixels becomes a blob, and the pixels without depth go to the nearest group in the image.
        Returns [blob] when there is nothing to split."""
        cell, close = self.SPLIT_CELL_M, self.SPLIT_CLOSE_CELLS
        pts, (v, u) = self._points(blob, depth, pose)
        if len(v) < 2 * MIN_AREA:
            return [blob]
        ij = np.floor(pts[:, :2] / cell).astype(int)
        ij -= ij.min(axis=0) - close
        grid = np.zeros(ij.max(axis=0) + close + 1, bool)
        grid[ij[:, 0], ij[:, 1]] = True
        labels, n = ndimage.label(ndimage.binary_closing(grid, iterations=close) | grid)
        group = labels[ij[:, 0], ij[:, 1]]                              # group of every valid pixel
        sizes = np.bincount(group, minlength=n + 1)
        big = [g for g in range(1, n + 1) if sizes[g] >= MIN_AREA]
        if len(big) < 2:
            return [blob]
        # every pixel of the blob (with or without depth) takes the group of the nearest big-group valid pixel
        seed = np.zeros(depth.shape, int)
        keep = np.isin(group, big)
        seed[v[keep], u[keep]] = group[keep]
        _, (iv, iu) = ndimage.distance_transform_edt(seed == 0, return_indices=True)
        owner = np.where(blob["mask"], seed[iv, iu], 0)
        return [blob_from_mask(owner == g, blob) for g in big]


class WristCamera(Camera):
    """The camera on the wrist, moving with the arm: from above an object, finds where to grasp it."""

    CAMERA = "wrist"
    MAX_HUE_DIFF = 0.05          # the target's blob has the hue the head camera measured
    MAX_DIST_M = 0.08            # m, and lies within this distance (x, y) of where the head camera put it
    TOP_TOL = 0.005              # m, the top surface: points within this much of the blob's highest point
    MIN_TOP_PX = 20              # pixels needed on the top surface
    TABLE_RING_PX = (10, 30)     # px, the ring around the target's blob where the table's height is measured
    ROUND_RATIO = 1.15           # top surfaces whose bounding rectangles vary less than this with the angle are round
    # depth backup (see _depth_blob): the target when no colour blob matches it
    DEPTH_BACKUP = True
    SURFACE_RING = (0.08, 0.14)  # m from the target: the supporting surface around it (table or belt)
    MIN_HEIGHT = 0.015           # m above that surface: the target's points
    ABOVE_TOP = 0.06             # m above the target's expected top: higher points are the gripper's own fingers
    BORDER_PX = 2                # px: a blob this close to the image's border is cut by it (whole=True)
    RING_RESIDUAL = 0.2          # a top whose points lie on a circle (residual / radius below this) is a ring: a cup's
                                 # rim

    def localize_grasp_point(self, target: dict, whole: bool = False) -> dict | None:
        """Finds `target` (an object blob of HeadCamera: its "hue" and "xyz" are used) in the wrist camera's
        images and returns the centre of its top surface, e.g. a bottle's cap, or None if it is not seen:
            position   [x, y, z] of the centre of the top surface, base frame (m)
            top_px     pixels of the top surface
            table_z    height (m) of the surface the object stands on, measured around it (None if not seen)
            yaw        direction (rad) of the top's longer side, for a rectangular top (a block): a gripper with
                       top_down_orientation(yaw) has its fingers parallel to the top's sides and closes across the
                       shorter one; None for a round top (bottle cap, cup rim, ball), where any direction fits
            size       (longer, shorter) side of the top's rectangle (m)
            blob       the target's blob in the wrist image
        The top surface is made of the blob's points with the minimum depth seen from above: those within TOP_TOL of
        its highest point (a robust maximum, the 99th percentile, so that a few noisy pixels do not set it). Depth
        along the camera's own axis would not do: the wrist camera looks 10-25 degrees off the vertical, so the
        points closest to it are the near side of the top (a cup's near rim, a block's near edge), not its centre.
        The depth camera measures nothing closer than 0.195 m: the camera must be at least that far from the top,
        otherwise the top has no depth and what is found is a lower part of the object.
        whole: if True, None also when the target's blob touches the image's border (only part of its top is seen:
        its centre and orientation would be wrong), e.g. on the belt, where a wrong correction costs the object."""
        # get the current wrist camera's images
        logger.debug("Localizing the grasp point")
        color, depth, pose = self.capture()

        # the target's blob: same hue as seen by the head camera, close to where the head camera put it
        candidates = []
        # a target found by the head's depth backup has no hue: it is looked for in depth (a colour blob near it would
        # be another object)
        for b in ([] if target["hue"] is None and self.DEPTH_BACKUP else find_blobs(color)):
            if target["hue"] is not None and hue_distance(b["hue"], target["hue"]) > self.MAX_HUE_DIFF:
                continue                # (without DEPTH_BACKUP, a target without a hue: any blob close to it)
            pts, vu = self._points(b, depth, pose)
            if len(pts) < MIN_AREA:
                continue
            dist = np.hypot(*(np.median(pts[:, :2], axis=0) - target["xyz"][:2]))
            if dist < self.MAX_DIST_M:
                candidates.append((dist, b, pts, vu))
        if not candidates and self.DEPTH_BACKUP:
            found = self._depth_blob(target, depth, pose)
            candidates = [] if found is None else [found]
        if not candidates:
            return None
        _, blob, pts, (v, u) = min(candidates, key=lambda c: c[0])
        h, w = blob["mask"].shape
        ys, xs = np.nonzero(blob["mask"])
        if whole and (ys.min() <= self.BORDER_PX or xs.min() <= self.BORDER_PX or ys.max() >= h - 1 - self.BORDER_PX
                      or xs.max() >= w - 1 - self.BORDER_PX):
            logger.debug("the target is cut by the image's border: its top would be measured wrong")
            return None

        # top surface: minimum depth seen from above, i.e. the highest points
        z = pts[:, 2]
        top = z >= np.percentile(z, 99) - self.TOP_TOL
        if top.sum() < self.MIN_TOP_PX:
            return None
        xy = pts[top][:, :2]
        centre, radius, residual = circle_fit(xy)
        if residual < self.RING_RESIDUAL * radius:
            # a ring, i.e. a cup's rim: the depth camera drops the pixels at depth jumps, so only arcs of the thin rim
            # are measured and their median leans towards them; the centre of the circle through them does not
            position, yaw, size = np.array([*centre, np.median(pts[top][:, 2])]), None, (2 * radius, 2 * radius)
        else:
            # a filled top (bottle cap, ball, block): its median, and the orientation of its rectangle
            position = np.median(pts[top], axis=0)
            yaw, size = self._top_orientation(xy)
        result = {"position": position, "top_px": int(top.sum()), "blob": blob,
                  "table_z": self._surface_height(blob, color, depth, pose), "yaw": yaw, "size": size}

        if self.debug_dir is not None:
            top_mask = np.zeros(blob["mask"].shape, bool)
            top_mask[v[top], u[top]] = True
            self.save_debug([blob_from_mask(top_mask, blob)], suffix="top")
        return result

    def _depth_blob(self, target: dict, depth: np.ndarray,
                    pose: Pose) -> tuple[float, dict, np.ndarray, tuple[np.ndarray, np.ndarray]] | None:
        """The target found in the depth image only, when the colour filter did not find it (an unsaturated object,
        or one found by the head's depth backup, without a hue): the supporting surface around the target's expected
        position (20th percentile of the points SURFACE_RING away from it), the points MIN_HEIGHT above it, within
        MAX_DIST_M of the target and not above its expected top + ABOVE_TOP (the gripper's fingers are in the image),
        and of them the connected region of the image with the most points. Returns (distance from the target, blob,
        its points, their pixels (v, u)) as the colour candidates of localize_grasp_point, or None."""
        valid = depth > 0
        vv, uu = np.nonzero(valid)
        pts = deproject(uu, vv, depth[vv, uu], self.K_color, pose)
        d = np.hypot(pts[:, 0] - target["xyz"][0], pts[:, 1] - target["xyz"][1])
        ring = (d > self.SURFACE_RING[0]) & (d < self.SURFACE_RING[1])
        if ring.sum() < MIN_AREA:
            return None
        surface = float(np.percentile(pts[ring, 2], 20))
        top = target.get("z_top") if target.get("z_top") is not None else target["xyz"][2]
        sel = (d < self.MAX_DIST_M) & (pts[:, 2] > surface + self.MIN_HEIGHT) & (pts[:, 2] < top + self.ABOVE_TOP)
        image = np.zeros(depth.shape, bool)
        image[vv[sel], uu[sel]] = True
        labels, n = ndimage.label(ndimage.binary_opening(image, iterations=1))
        if n == 0:
            return None
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        sizes[0] = 0
        mask = labels == int(np.argmax(sizes))
        if mask.sum() < MIN_AREA:
            return None
        blob = blob_from_mask(mask, {"hue": None, "rgb": None, "source": "depth"})
        bpts, vu = self._points(blob, depth, pose)
        logger.debug(f"wrist camera: target found in depth only ({int(mask.sum())} px)")
        return float(np.hypot(*(np.median(bpts[:, :2], axis=0) - target["xyz"][:2]))), blob, bpts, vu

    def _surface_height(self, blob: dict, color: np.ndarray, depth: np.ndarray, pose: Pose) -> float | None:
        """Height (m) of the surface around `blob`: the median height of the points in a ring TABLE_RING_PX pixels
        around it that belong to no saturated blob (not an object, not the container). It is the table, or the belt,
        where the object stands, measured right there: the container's own height is no estimate of it (a box's walls
        are high)."""
        near = ndimage.binary_dilation(blob["mask"], iterations=self.TABLE_RING_PX[1])
        inner = ndimage.binary_dilation(blob["mask"], iterations=self.TABLE_RING_PX[0])
        ring = near & ~inner & ~hsv_mask(color) & (depth > 0)
        if ring.sum() < MIN_AREA:
            return None
        v, u = np.nonzero(ring)
        return float(np.median(deproject(u, v, depth[v, u], self.K_color, pose)[:, 2]))

    def _top_orientation(self, xy: np.ndarray) -> tuple[float | None, tuple[float, float]]:
        """Orientation of a top surface seen from above: see perception_utils.top_orientation."""
        return top_orientation(xy, self.ROUND_RATIO)
