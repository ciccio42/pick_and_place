"""Stateless helpers for the perception: camera geometry, the HSV colour filter, blobs and debug images.
The pipeline that uses them is the Perception class in utils/perception.py."""
from __future__ import annotations

from typing import TYPE_CHECKING

import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim

# HSV thresholds (0-1 scale), measured on the example scenes: table, robot, belt and background have saturation
# <= 0.13, the container and the objects >= 0.56. V removes the almost black pixels, where hue is meaningless.
S_MIN, V_MIN = 0.30, 0.08
MIN_AREA = 150          # pixels: smaller blobs are noise or slivers of an object at the image border


# ---------------------------------------------------------------- camera geometry

def camera_pose(sim: Sim, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (columns: optical x right, y down, z forward) and position of a camera in the base frame.
    From env/cameras.json, as env/world.py mounts them: "head" is fixed in the base frame, "wrist" is in link6's frame,
    so its pose follows the arm's current joint angles (which the robot knows)."""
    from env import world
    c = json.loads(world.CAMERAS.read_text())[camera]
    z = np.subtract(c["target"], c["position"]).astype(float)
    x = np.cross(z, c["up"])
    z, x = z / np.linalg.norm(z), x / np.linalg.norm(x)
    R, t = np.column_stack([x, np.cross(z, x), z]), np.array(c["position"], float)
    if camera == "wrist":
        R6 = sim.data.body("link6").xmat.reshape(3, 3)
        R, t = R6 @ R, sim.data.body("link6").xpos + R6 @ t
    return R, t


def deproject(u: np.ndarray | float, v: np.ndarray | float, z: np.ndarray | float, K: np.ndarray,
              pose: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Pixels (u, v) at depth z (m, along the optical axis) -> 3D points, (N, 3) or (3,) for scalars.
    In the camera's optical frame, or in the base frame if the camera's pose (R, t) is given."""
    u, v, z = np.asarray(u, float), np.asarray(v, float), np.asarray(z, float)
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    return p if pose is None else p @ pose[0].T + pose[1]


def align_depth_to_color(depth: np.ndarray, K_depth: np.ndarray, K_color: np.ndarray,
                         color_shape: tuple[int, int] = (480, 848)) -> np.ndarray:
    """Resamples a depth image onto the colour image's pixels: out[v, u] is the depth (m) seen by colour pixel (u, v).

    In this cell each camera's depth and colour streams share position and orientation (env/world.py mounts both on
    the same body); only the field of view differs. A colour pixel and the depth pixel that sees the same point are
    therefore related by the intrinsics alone, and the depth along the optical axis is the same in both:
        x = (u_c - cx_c) / fx_c            (normalised image coordinates, equal for the two streams)
        u_d = fx_d * x + cx_d
    Nearest-neighbour sampling: interpolating would mix object and background at edges, and 0 (no measurement)
    with valid values. Colour pixels whose ray falls outside the depth image get 0. The colour field of view is
    narrower, so with the D435 values every colour pixel has a depth pixel.
    """
    h, w = color_shape
    v_c, u_c = np.mgrid[0:h, 0:w].astype(float)
    x = (u_c - K_color[0, 2]) / K_color[0, 0]
    y = (v_c - K_color[1, 2]) / K_color[1, 1]
    u_d = np.rint(K_depth[0, 0] * x + K_depth[0, 2]).astype(int)
    v_d = np.rint(K_depth[1, 1] * y + K_depth[1, 2]).astype(int)
    inside = (u_d >= 0) & (u_d < depth.shape[1]) & (v_d >= 0) & (v_d < depth.shape[0])
    out = np.zeros(color_shape, dtype=depth.dtype)
    out[inside] = depth[v_d[inside], u_d[inside]]
    return out


# ---------------------------------------------------------------- colour filter and blobs

def hsv_mask(color: np.ndarray, s_min: float = S_MIN, v_min: float = V_MIN) -> np.ndarray:
    """True where a pixel is saturated enough to be an object or the container (not table, robot, belt, shadow)."""
    hsv = np.asarray(Image.fromarray(color).convert("HSV")).astype(np.float32) / 255
    mask = (hsv[..., 1] > s_min) & (hsv[..., 2] > v_min)
    mask = ndimage.binary_opening(mask, iterations=1)        # drop isolated pixels
    return ndimage.binary_fill_holes(mask)                    # fill holes inside a blob (highlights, dark spots)


def hue_classes(hue: np.ndarray, mask: np.ndarray, min_count: int = MIN_AREA, bins: int = 48) -> np.ndarray:
    """Splits the masked pixels by colour: finds the peaks of the (circular) hue histogram and gives each pixel the
    index of the nearest peak; -1 outside the mask. Objects that overlap in the image but have different colours
    end up in different classes."""
    hist = np.bincount((hue[mask] * bins).astype(int) % bins, minlength=bins).astype(float)
    smooth = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))
    peaks = [i for i in range(bins) if smooth[i] >= min_count
             and smooth[i] >= smooth[(i - 1) % bins] and smooth[i] > smooth[(i + 1) % bins]]
    out = np.full(hue.shape, -1, int)
    if not peaks:
        return out
    centres = (np.array(peaks) + 0.5) / bins
    d = np.abs(hue[mask][:, None] - centres[None, :])
    out[mask] = np.argmin(np.minimum(d, 1 - d), axis=1)      # circular distance: red sits at both 0 and 1
    return out


def blob_from_mask(mask: np.ndarray, base: dict | None = None) -> dict:
    """A blob dict for `mask`, recomputing its pixel geometry (mask, area, centroid, bbox); the other fields
    (hue, rgb, ...) are copied from `base`, if given."""
    v, u = np.nonzero(mask)
    return dict(base or {}, mask=mask, area=int(mask.sum()), centroid=(float(u.mean()), float(v.mean())),
                bbox=(int(u.min()), int(v.min()), int(u.max()), int(v.max())))


def find_blobs(color: np.ndarray, min_area: int = MIN_AREA) -> list[dict]:
    """Connected saturated regions of the colour image, one colour each, largest first. Each blob is a dict:
    mask (bool image), area (px), centroid (u, v), bbox (u0, v0, u1, v1), hue (median, 0-1), rgb (median).
    Two touching objects of the same colour stay one blob."""
    mask = hsv_mask(color)
    hue = np.asarray(Image.fromarray(color).convert("HSV"))[..., 0].astype(np.float32) / 255
    classes = hue_classes(hue, mask, min_area)
    blobs = []
    for k in range(classes.max() + 1):
        labels, n = ndimage.label(ndimage.binary_opening(classes == k, iterations=1))
        for i in range(1, n + 1):
            m = labels == i
            if m.sum() >= min_area:
                blobs.append(blob_from_mask(m, {"hue": float(np.median(hue[m])), "rgb": np.median(color[m], axis=0)}))
    return sorted(blobs, key=lambda b: b["area"], reverse=True)


def hue_distance(a: float, b: float) -> float:
    """Distance between two hues on the colour circle (0-1 scale: 0 and 1 are both red)."""
    d = abs(a - b)
    return min(d, 1 - d)



def top_orientation(xy: np.ndarray, round_ratio: float) -> tuple[float | None, tuple[float, float]]:
    """Orientation of a top surface seen from above (points xy, base frame): its minimum-area bounding rectangle,
    searched every degree over 90 degrees (extents between the 2nd and 98th percentile, robust to noise). The
    smallest rectangle is aligned with a rectangular top's sides, also when they are almost equal (a square block),
    where the principal axes would be ambiguous. Returns (direction of the longer side, or None when the top is
    round, i.e. the rectangle's area changes by less than round_ratio with the angle; (longer side, shorter side))."""
    best, areas = None, []
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(a), np.sin(a)
        u, v = xy @ [c, s], xy @ [-s, c]
        eu, ev = np.subtract(*np.percentile(u, [98, 2])), np.subtract(*np.percentile(v, [98, 2]))
        areas.append(eu * ev)
        if best is None or eu * ev < best[0]:
            best = (eu * ev, a, eu, ev)
    _, a, eu, ev = best
    size = (float(max(eu, ev)), float(min(eu, ev)))
    if max(areas) / min(areas) < round_ratio:
        return None, size
    return float(a if eu >= ev else a + np.pi / 2), size


def min_area_rectangle(xy: np.ndarray, percentile: float = 1.0) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Minimum-area rectangle around 2D points, searched every degree over 90 degrees; the extents along each
    direction go from the `percentile`-th to the (100 - percentile)-th percentile, so a few noisy points do not
    stretch it. Returns (centre, yaw of its first side, (length along yaw, length across))."""
    best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(a), np.sin(a)
        u, v = xy @ [c, s], xy @ [-s, c]
        lo_u, hi_u = np.percentile(u, [percentile, 100 - percentile])
        lo_v, hi_v = np.percentile(v, [percentile, 100 - percentile])
        if best is None or (hi_u - lo_u) * (hi_v - lo_v) < best[0]:
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            best = ((hi_u - lo_u) * (hi_v - lo_v), np.array([cu * c - cv * s, cu * s + cv * c]), float(a),
                    (float(hi_u - lo_u), float(hi_v - lo_v)))
    return best[1], best[2], best[3]


def circle_fit(xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares circle through 2D points (algebraic fit): (centre, radius, residual), the residual being the
    standard deviation of the points' distances from the circle. Partial arcs give the full circle's centre."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    (cx, cy, c), *_ = np.linalg.lstsq(A, (xy ** 2).sum(axis=1), rcond=None)
    radius = float(np.sqrt(max(c + cx ** 2 + cy ** 2, 0.0)))
    residual = float(np.std(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - radius))
    return np.array([cx, cy]), radius, residual

# ---------------------------------------------------------------- debug images

def depth_to_uint8(depth: np.ndarray, max_depth: float = 1.5) -> np.ndarray:
    """Depth (m) -> greyscale for viewing: 0..max_depth m maps to 0..255, farther is clipped to 255.
    Plain `depth * 255` wraps around above 1 m (1.2 m -> 306 -> 50 in uint8) and shows far things as near."""
    return (np.clip(depth / max_depth, 0, 1) * 255).astype(np.uint8)


def save_debug_images(folder: str, prefix: str, color: np.ndarray | None = None, depth: np.ndarray | None = None,
                      max_depth: float = 1.5) -> None:
    """Saves <folder>/<prefix>_color.png and <prefix>_depth.png (depth as greyscale, see depth_to_uint8)."""
    os.makedirs(folder, exist_ok=True)
    if color is not None:
        Image.fromarray(color).save(os.path.join(folder, f"{prefix}_color.png"))
    if depth is not None:
        Image.fromarray(depth_to_uint8(depth, max_depth)).save(os.path.join(folder, f"{prefix}_depth.png"))


def draw_blobs(color: np.ndarray, result: dict) -> np.ndarray:
    """Debug picture: the bin tinted blue, the objects tinted magenta, a white cross on each centroid."""
    img = color.astype(np.float32)
    tinted = [(o, (255, 0, 255)) for o in result["objects"]]
    if result["bin"] is not None:
        tinted.insert(0, (result["bin"], (0, 120, 255)))
    for b, tint in tinted:
        img[b["mask"]] = 0.5 * img[b["mask"]] + 0.5 * np.array(tint)
        u, v = (int(round(c)) for c in b["centroid"])
        img[max(v - 6, 0):v + 7, u] = img[v, max(u - 6, 0):u + 7] = 255
    return img.astype(np.uint8)
