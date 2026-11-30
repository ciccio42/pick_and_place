"""The perception: from a camera's colour and depth images to the bin, the objects and the grasp points, in 3D.

    Perception          a camera of the scene: reads its images, aligns depth to colour, locates blobs in 3D
    HeadPerception      the egocentric camera, fixed: the bin and the objects, once at the start
    WristPerception     the wrist camera, moving with the arm: the grasp point of one object, from above it

Their stateless building blocks are in utils/perception_utils.py."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from utils.perception_utils import (MIN_AREA, align_depth_to_color, blob_from_mask, camera_pose, deproject, draw_blobs,
                                    find_blobs, hue_distance, save_debug_images)

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim

Pose = tuple[np.ndarray, np.ndarray]    # (R, t): a camera's rotation and position in the base frame


class Perception():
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
        depth = align_depth_to_color(self.sim.depth(self.CAMERA), self.K_depth, self.K_color, color.shape[:2])
        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, f"{self.CAMERA}_{self.n_captures}", color, depth)
        self.n_captures += 1
        return color, depth, camera_pose(self.sim, self.CAMERA)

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


class HeadPerception(Perception):
    """The egocentric camera, fixed beside the arm: sees the whole table. Finds the bin and the objects."""

    CAMERA = "head"
    # merging the pieces of the bin (see _merge_into_bin)
    BIN_MAX_GAP_PX = 40          # px, in the image
    BIN_MAX_DIST_M = 0.2         # m, in 3D: the container is at most 0.26 m wide and at the start no object is over it
    BIN_MAX_HUE_DIFF = 0.04
    # splitting overlapping objects of one colour (see _split_by_depth)
    SPLIT_CELL_M = 0.005         # m, side of the top-down grid
    SPLIT_CLOSE_CELLS = 1        # cells: closing that bridges the depth noise inside one object

    def localize_objects(self) -> dict:
        """Finds the bin and the objects with an HSV filter: the largest saturated blob is the bin, the others are
        objects. Returns {"bin": blob or None, "objects": [blob, ...]}; see find_blobs and _locate for a blob's
        fields ("xyz": a point of its visible surface, base frame)."""
        color, depth, pose = self.capture()
        blobs = [self._locate(b, depth, pose) for b in find_blobs(color)]
        bin_blob, objects = None, []
        if blobs:                       # largest blob = bin, plus the pieces of it that the filter split off
            bin_blob, objects = self._merge_into_bin(blobs[0], blobs[1:])
            bin_blob = self._locate(bin_blob, depth, pose)
        # objects of the same colour that overlap in the image: separate them in 3D
        objects = [self._locate(p, depth, pose) for o in objects for p in self._split_by_depth(o, depth, pose)]
        result = {"bin": bin_blob, "objects": objects}
        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, f"{self.CAMERA}_blobs", draw_blobs(color, result))
        return result

    def _merge_into_bin(self, bin_blob: dict, others: list[dict]) -> tuple[dict, list[dict]]:
        """Moves into the bin the blobs of its hue that are pieces of it, cut off by the robot, a shadow or the image
        border: those within BIN_MAX_GAP_PX of it in the image, or (when both have a 3D position) within
        BIN_MAX_DIST_M of it. Returns (bin blob, remaining blobs)."""
        gap = ndimage.distance_transform_edt(~bin_blob["mask"])
        mask, keep = bin_blob["mask"].copy(), []
        for b in others:
            p, q = b.get("xyz_cam"), bin_blob.get("xyz_cam")
            near_px = gap[b["mask"]].min() < self.BIN_MAX_GAP_PX
            near_m = p is not None and q is not None and np.linalg.norm(p - q) < self.BIN_MAX_DIST_M
            if hue_distance(b["hue"], bin_blob["hue"]) < self.BIN_MAX_HUE_DIFF and (near_px or near_m):
                mask |= b["mask"]
            else:
                keep.append(b)
        return blob_from_mask(mask, bin_blob), keep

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


class WristPerception(Perception):
    """The camera on the wrist, moving with the arm: from above an object, finds where to grasp it."""

    CAMERA = "wrist"
    MAX_HUE_DIFF = 0.05          # the target's blob has the hue the head camera measured
    MAX_DIST_M = 0.08            # m, and lies within this distance (x, y) of where the head camera put it

    def localize_grasp_point(self, target: dict) -> dict | None:
        """"""
        pass
