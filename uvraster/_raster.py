from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image, ImageDraw

from ._coverage import bounds, spans
from ._texture import AtlasRegion, image_size, pixels


@dataclass(eq=False)
class Mesh:
    """A textured triangle mesh in canvas coordinates, with a draw-wide tint and clip."""

    texture: Image.Image | AtlasRegion
    vertices: ArrayLike
    uv: ArrayLike
    triangles: ArrayLike
    tint: tuple[float, float, float, float] = (1, 1, 1, 1)
    blend: Literal["normal", "add", "multiply", "screen"] = "normal"
    clip: ArrayLike | None = None


def _real_array(values, label):
    array = np.asarray(values)
    if array.dtype.kind == "O":
        valid = all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_))
                    for v in array.flat)
    else:
        valid = array.dtype.kind in "iuf"
    if not valid:
        raise ValueError(f"{label} must contain real numbers")
    try:
        with np.errstate(over="ignore"):
            return array.astype(np.float64, copy=False)
    except OverflowError as error:
        raise ValueError(f"{label} exceeds floating-point range") from error


def _points(values, label):
    points = _real_array(values, label)
    if points.shape == (0,):
        return points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"{label} must contain finite (x, y) pairs")
    return points


def _sample(texture, uv):
    height, width = texture.shape[:2]
    # Normalized edges correspond to half a texel beyond the outer pixel centers.
    x, y = (np.clip(uv, 0, 1) * (width, height) - 0.5).T
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    left, top = x.astype(int), y.astype(int)
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    fx, fy = (x - left)[:, None], (y - top)[:, None]
    upper = texture[top, left] * (1 - fx) + texture[top, right] * fx
    lower = texture[bottom, left] * (1 - fx) + texture[bottom, right] * fx
    return upper * (1 - fy) + lower * fy


def _draw_triangle(layer, origin, triangle, uv, texture):
    ox, oy = origin
    height, width = layer.shape[:2]
    box = bounds(triangle, ox + width, oy + height)
    pixel_budget = 65_536
    rows_per_batch = min(1024, max(1, pixel_budget // max(1, box[2] - box[0])))
    scanlines = spans(triangle, box)
    while batch := list(islice(scanlines, rows_per_batch)):
        y, left, stop, first, last = zip(*batch)
        y, left, stop = np.asarray(y), np.asarray(left), np.asarray(stop)
        start_uv, end_uv = np.asarray(first) @ uv, np.asarray(last) @ uv
        distance = np.maximum(1, stop - left - 1)
        for x in range(left.min(), stop.max(), pixel_budget):
            columns = np.arange(x, min(x + pixel_budget, stop.max()))
            row, offset = np.nonzero((columns >= left[:, None]) & (columns < stop[:, None]))
            col = x + offset
            fraction = ((col - left[row]) / distance[row])[:, None]
            coords = start_uv[row] * (1 - fraction) + end_uv[row] * fraction
            layer[y[row] - oy, col - ox] = _sample(texture, coords)


def _composite(dst, src, blend):
    """Composite a premultiplied layer onto a premultiplied canvas in place."""
    source, sa = src[..., :3], src[..., 3:]
    target, da = dst[..., :3], dst[..., 3:]
    if blend == "add":
        target[:] = np.minimum(1, target + source)
        da[:] = np.maximum(sa, da)
        return
    if blend == "normal":
        target[:] = source + target * (1 - sa)
    elif blend == "multiply":
        target[:] = source * (1 - da) + target * (1 - sa) + source * target
    else:  # screen
        target[:] = source + target - source * target
    da[:] = sa + da * (1 - sa)


def _draw(canvas, mesh, cache, texture_alpha):
    vertices = _points(mesh.vertices, "vertices")
    uv = _points(mesh.uv, "uv")
    faces = np.asarray(mesh.triangles)
    if faces.shape in ((0,), (0, 3)) and faces.dtype.kind in "iuf":
        faces = np.empty((0, 3), dtype=int)
    if len(vertices) != len(uv):
        raise ValueError("each vertex must have one UV pair")
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError("triangles must contain in-range integer index triples")
    tint = _real_array(mesh.tint, "tint")
    if tint.shape != (4,) or not np.all((tint >= 0) & (tint <= 1)):
        raise ValueError("tint must contain four components in [0, 1]")
    if mesh.blend not in ("normal", "add", "multiply", "screen"):
        raise ValueError("unknown blend mode")
    clip = None if mesh.clip is None else _points(mesh.clip, "clip")
    if clip is not None and len(clip) < 3:
        raise ValueError("clip requires at least three points")
    if not faces.size:
        return
    height, width = canvas.shape[:2]
    x0, y0, x1, y1 = bounds(vertices[np.unique(faces)], width, height)
    if x1 <= x0 or y1 <= y0:
        return
    key = id(mesh.texture)
    if key not in cache:
        # Retain the original object so its identity stays unique for streamed draws.
        cache[key] = (mesh.texture, pixels(mesh.texture, texture_alpha))
    texture = cache[key][1]
    layer = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.float32)
    for face in faces:
        _draw_triangle(layer, (x0, y0), vertices[face], uv[face], texture)
    layer *= tint
    layer[..., :3] *= tint[3]
    if clip is not None:
        mask = Image.new("L", (x1 - x0, y1 - y0))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in clip - (x0, y0)], fill=255)
        layer *= np.asarray(mask)[..., None] / 255
    _composite(canvas[y0:y1, x0:x1], layer, mesh.blend)


def rasterize(
    meshes: Iterable[Mesh],
    size: tuple[int, int],
    *,
    texture_alpha: Literal["straight", "premultiplied"] = "straight",
) -> Image.Image:
    """Render meshes in iteration order to a transparent, straight-alpha RGBA image."""
    width, height = image_size(size)
    if texture_alpha not in ("straight", "premultiplied"):
        raise ValueError("texture_alpha must be 'straight' or 'premultiplied'")
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    cache = {}
    for mesh in meshes:
        _draw(canvas, mesh, cache, texture_alpha)
    alpha = canvas[..., 3:]
    np.divide(canvas[..., :3], alpha, out=canvas[..., :3], where=alpha > 0)
    np.clip(canvas, 0, 1, out=canvas)
    canvas *= 255
    np.rint(canvas, out=canvas)
    canvas[..., :3][canvas[..., 3] == 0] = 0
    return Image.fromarray(canvas.astype(np.uint8))
