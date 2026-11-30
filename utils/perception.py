"""The perception pipeline: from a camera's colour and depth images to the bin and the objects, in 3D.
Its stateless building blocks are in utils/perception_utils.py."""
import numpy as np
from scipy import ndimage

from utils.perception_utils import (MIN_AREA, align_depth_to_color, blob_from_mask, deproject, draw_blobs,
                                    find_blobs, hue_distance, save_debug_images)


class Perception():
    # merging the pieces of the bin (see _merge_into_bin)
    BIN_MAX_GAP_PX = 40          # px, in the image
    BIN_MAX_DIST_M = 0.2         # m, in 3D: the container is at most 0.26 m wide and at the start no object is over it
    BIN_MAX_HUE_DIFF = 0.04
    # splitting overlapping objects of one colour (see _split_by_depth)
    SPLIT_CELL_M = 0.005         # m, side of the top-down grid
    SPLIT_CLOSE_CELLS = 1        # cells: closing that bridges the depth noise inside one object

    def __init__(self, K_depth: np.ndarray, K_color: np.ndarray, debug_dir: str = None):
        """K_depth, K_color: sim.intrinsics("depth") and sim.intrinsics("color").
        debug_dir: if given, the preprocessed images are saved there; None (default) saves nothing."""
        self.K_depth = K_depth
        self.K_color = K_color
        self.debug_dir = debug_dir

    def get_object_positions(self, color_image: np.ndarray, depth_image: np.ndarray, pose=None):
        """
        Finds the objects and the bin in a camera's images with an HSV filter.
        The largest saturated blob is taken as the bin, the others as objects.
        pose: (R, t) of the camera in the base frame (see perception_utils.camera_pose); without it only xyz_cam is
        filled and overlapping objects of one colour are not split.
        Returns {"bin": blob or None, "objects": [blob, ...]}; see find_blobs and _locate for a blob's fields.
        """
        color_image, depth_image = self._preprocess(color_image, depth_image)
        blobs = [self._locate(b, depth_image, pose) for b in find_blobs(color_image)]
        bin_blob, objects = None, []
        if blobs:                       # largest blob = bin, plus the pieces of it that the filter split off
            bin_blob, objects = self._merge_into_bin(blobs[0], blobs[1:])
            bin_blob = self._locate(bin_blob, depth_image, pose)
        if pose is not None:            # objects of the same colour that overlap in the image: separate them in 3D
            objects = [self._locate(p, depth_image, pose)
                       for o in objects for p in self._split_by_depth(o, depth_image, pose)]
        result = {"bin": bin_blob, "objects": objects}

        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "blobs", draw_blobs(color_image, result))
        return result

    def _preprocess(self, color_image: np.ndarray, depth_image: np.ndarray):
        """Aligns the depth image to the colour image: afterwards depth[v, u] belongs to color[v, u]."""
        depth_image = align_depth_to_color(depth_image, self.K_depth, self.K_color, color_image.shape[:2])
        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "aligned", color_image, depth_image)
        return color_image, depth_image

    def _locate(self, blob: dict, depth: np.ndarray, pose=None) -> dict:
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

    def _merge_into_bin(self, bin_blob: dict, others: list):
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

    def _split_by_depth(self, blob: dict, depth: np.ndarray, pose) -> list:
        """Splits a blob that covers several objects of the same colour, one in front of the other in the image.
        Objects stand apart on the table, so seen from above (x, y in the base frame) their points form separate
        groups, while one object (a cup's front rim and inner back wall included) stays one group. The blob's valid
        pixels are projected on a top-down grid, the grid is closed (noise) and labelled; every group with at least
        MIN_AREA pixels becomes a blob, and the pixels without depth go to the nearest group in the image.
        Returns [blob] when there is nothing to split."""
        cell, close = self.SPLIT_CELL_M, self.SPLIT_CLOSE_CELLS
        valid = blob["mask"] & (depth > 0)
        v, u = np.nonzero(valid)
        if len(v) < 2 * MIN_AREA:
            return [blob]
        pts = deproject(u, v, depth[v, u], self.K_color, pose)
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
