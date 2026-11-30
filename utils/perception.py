import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

# HSV thresholds (0-1 scale), measured on the example scenes: table, robot, belt and background have saturation
# <= 0.13, the container and the objects >= 0.56. V removes the almost black pixels, where hue is meaningless.
S_MIN, V_MIN = 0.30, 0.08
MIN_AREA = 150          # pixels: smaller blobs are noise or slivers of an object at the image border

def align_depth_to_color(depth: np.ndarray, K_depth: np.ndarray, K_color: np.ndarray,
                         color_shape: tuple = (480, 848)) -> np.ndarray:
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


def depth_to_uint8(depth: np.ndarray, max_depth: float = 1.5) -> np.ndarray:
    """Depth (m) -> greyscale for viewing: 0..max_depth m maps to 0..255, farther is clipped to 255.
    Plain `depth * 255` wraps around above 1 m (1.2 m -> 306 -> 50 in uint8) and shows far things as near."""
    return (np.clip(depth / max_depth, 0, 1) * 255).astype(np.uint8)


def save_debug_images(folder: str, prefix: str, color: np.ndarray = None, depth: np.ndarray = None,
                      max_depth: float = 1.5):
    """Saves <folder>/<prefix>_color.png and <prefix>_depth.png (depth as greyscale, see depth_to_uint8)."""
    os.makedirs(folder, exist_ok=True)
    if color is not None:
        Image.fromarray(color).save(os.path.join(folder, f"{prefix}_color.png"))
    if depth is not None:
        Image.fromarray(depth_to_uint8(depth, max_depth)).save(os.path.join(folder, f"{prefix}_depth.png"))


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


def find_blobs(color: np.ndarray, min_area: int = MIN_AREA) -> list:
    """Connected saturated regions of the colour image, one colour each, largest first. Each blob is a dict:
    mask (bool image), area (px), centroid (u, v), bbox (u0, v0, u1, v1), hue (median, 0-1), rgb (median).
    Two touching objects of the same colour stay one blob."""
    mask = hsv_mask(color)
    hue = np.asarray(Image.fromarray(color).convert("HSV"))[..., 0].astype(np.float32) / 255
    classes = hue_classes(hue, mask, min_area)
    regions = []
    for k in range(classes.max() + 1):
        labels, n = ndimage.label(ndimage.binary_opening(classes == k, iterations=1))
        regions += [labels == i for i in range(1, n + 1)]
    blobs = []
    for m in regions:
        area = int(m.sum())
        if area < min_area:
            continue
        v, u = np.nonzero(m)
        blobs.append({"mask": m, "area": area, "centroid": (float(u.mean()), float(v.mean())),
                      "bbox": (int(u.min()), int(v.min()), int(u.max()), int(v.max())),
                      "hue": float(np.median(hue[m])), "rgb": np.median(color[m], axis=0)})
    return sorted(blobs, key=lambda b: b["area"], reverse=True)


def camera_pose(sim, camera: str):
    """Rotation (columns: optical x right, y down, z forward) and position of a camera in the base frame.
    From env/cameras.json, as env/world.py mounts them: "head" is fixed in the base frame, "wrist" is in link6's frame,
    so its pose follows the arm's current joint angles (which the robot knows)."""
    from env import world
    c = json.loads(world.CAMERAS.read_text())[camera]
    z = np.subtract(c["target"], c["position"]).astype(float)
    x = np.cross(z, c["up"])
    z, x = z / np.linalg.norm(z), x / np.linalg.norm(x)
    R, t = np.column_stack([x, np.cross(z, x)]), np.array(c["position"], float)
    R = np.column_stack([R, z])
    if camera == "wrist":
        R6 = sim.data.body("link6").xmat.reshape(3, 3)
        R, t = R6 @ R, sim.data.body("link6").xpos + R6 @ t
    return R, t


class Perception():
    def __init__(self, K_depth: np.ndarray, K_color: np.ndarray, debug_dir: str = None):
        """K_depth, K_color: sim.intrinsics("depth") and sim.intrinsics("color").
        debug_dir: if given, the preprocessed images are saved there; None (default) saves nothing."""
        self.K_depth = K_depth
        self.K_color = K_color
        self.debug_dir = debug_dir

    def _preprocess(self, color_image: np.ndarray, depth_image: np.ndarray):
        """
        Preprocess the color and depth images for object detection.
        This is a placeholder implementation. You can replace it with your own preprocessing logic.
        """
        # 1. Align the depth image to the colour image: after this, depth[v, u] belongs to color[v, u]
        depth_image = align_depth_to_color(depth_image, self.K_depth, self.K_color, color_image.shape[:2])
        
        # save the images for debugging, only if a folder was given
        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "aligned", color_image, depth_image)

        return color_image, depth_image

    def _locate(self, blob: dict, depth: np.ndarray, pose=None):
        """Adds the blob's 3D position: the centroid pixel's ray, at the median depth of the blob's valid pixels.
        xyz_cam is in the camera's optical frame; xyz (if a pose (R, t) is given) in the base frame.
        It is a point on the visible surface, not the object's centre."""
        valid = blob["mask"] & (depth > 0)
        blob["valid_px"] = int(valid.sum())
        if blob["valid_px"] == 0:
            blob["xyz_cam"] = blob["xyz"] = None
            return blob
        z = float(np.median(depth[valid]))
        u, v = blob["centroid"]
        K = self.K_color
        blob["xyz_cam"] = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        blob["xyz"] = None if pose is None else pose[0] @ blob["xyz_cam"] + pose[1]
        return blob

    def get_object_positions(self, color_image: np.ndarray, depth_image: np.ndarray, pose=None):
        """
        Finds the objects and the bin in a camera's images with an HSV filter.
        The largest saturated blob is taken as the bin, the others as objects.
        pose: (R, t) of the camera in the base frame (see camera_pose); without it only xyz_cam is filled.
        Returns {"bin": blob or None, "objects": [blob, ...]}; see find_blobs and _locate for a blob's fields.
        """
        color_image, depth_image = self._preprocess(color_image, depth_image)
        blobs = [self._locate(b, depth_image, pose) for b in find_blobs(color_image)]
        if blobs:                       # largest blob = bin, plus the pieces of it that the filter split off
            bin_blob, others = merge_into_bin(blobs[0], blobs[1:])
            blobs = [self._locate(bin_blob, depth_image, pose)] + others
        result = {"bin": blobs[0] if blobs else None, "objects": blobs[1:]}

        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "blobs", draw_blobs(color_image, result))
        return result


def merge_into_bin(bin_blob: dict, others: list, max_gap_px: float = 40, max_dist_m: float = 0.2,
                   max_hue_diff: float = 0.04):
    """Moves into the bin the blobs of its hue that are pieces of it, cut off by the robot, a shadow or the image
    border: those within max_gap_px of it in the image, or (when both have a 3D position) within max_dist_m of it.
    The container is at most 0.26 m wide and at the start no object is over it. Returns (bin blob, remaining blobs)."""
    dist = ndimage.distance_transform_edt(~bin_blob["mask"])
    mask, keep = bin_blob["mask"].copy(), []
    for b in others:
        dh = abs(b["hue"] - bin_blob["hue"])
        near_px = dist[b["mask"]].min() < max_gap_px
        p, q = b.get("xyz_cam"), bin_blob.get("xyz_cam")
        near_m = p is not None and q is not None and np.linalg.norm(p - q) < max_dist_m
        if min(dh, 1 - dh) < max_hue_diff and (near_px or near_m):
            mask |= b["mask"]
        else:
            keep.append(b)
    v, u = np.nonzero(mask)
    merged = dict(bin_blob, mask=mask, area=int(mask.sum()), centroid=(float(u.mean()), float(v.mean())),
                  bbox=(int(u.min()), int(v.min()), int(u.max()), int(v.max())))
    return merged, keep


def draw_blobs(color: np.ndarray, result: dict) -> np.ndarray:
    """Debug picture: the bin tinted blue, the objects tinted magenta, a white cross on each centroid."""
    img = color.astype(np.float32)
    for b, tint in [(result["bin"], (0, 120, 255))] * (result["bin"] is not None) + \
                   [(o, (255, 0, 255)) for o in result["objects"]]:
        img[b["mask"]] = 0.5 * img[b["mask"]] + 0.5 * np.array(tint)
        u, v = (int(round(c)) for c in b["centroid"])
        img[max(v - 6, 0):v + 7, u] = img[v, max(u - 6, 0):u + 7] = 255
    return img.astype(np.uint8)
