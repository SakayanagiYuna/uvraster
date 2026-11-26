from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np
from PIL import Image


@dataclass(frozen=True, eq=False)
class AtlasRegion:
    """A packed Pillow atlas region. Box and trim offsets use top-left coordinates."""

    page: Image.Image
    box: tuple[int, int, int, int]
    rotated_ccw: bool = False
    original_size: tuple[int, int] | None = None
    offset: tuple[int, int] = (0, 0)


_PIXEL_LIMIT = 64 * 1024 * 1024


def _integers(values, count, label):
    try:
        if len(values) != count or any(isinstance(v, (bool, np.bool_)) for v in values):
            raise ValueError
        return tuple(index(v) for v in values)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{label} requires {count} integers") from error


def image_size(size):
    width, height = _integers(size, 2, "image size")
    if width <= 0 or height <= 0 or width * height > _PIXEL_LIMIT:
        raise ValueError(f"image size must be positive and at most {_PIXEL_LIMIT} pixels")
    return width, height


def _unpack(region):
    left, top, right, bottom = _integers(region.box, 4, "atlas box")
    if not isinstance(region.rotated_ccw, (bool, np.bool_)):
        raise ValueError("rotated_ccw must be a boolean")
    if not (0 <= left < right <= region.page.width and 0 <= top < bottom <= region.page.height):
        raise ValueError("atlas box must fit inside the page")
    tile_width, tile_height = right - left, bottom - top
    if region.rotated_ccw:
        tile_width, tile_height = tile_height, tile_width
    size = image_size((tile_width, tile_height) if region.original_size is None else region.original_size)
    x, y = _integers(region.offset, 2, "trim offset")
    if x < 0 or y < 0 or x + tile_width > size[0] or y + tile_height > size[1]:
        raise ValueError("trimmed tile must fit inside the original texture")
    tile = region.page.crop((left, top, right, bottom))
    if tile.mode not in ("RGBA", "RGBa", "La"):
        tile = tile.convert("RGBA")
    if region.rotated_ccw:
        tile = tile.transpose(Image.Transpose.ROTATE_270)
    if tile.size == size:
        return tile
    texture = Image.new(tile.mode, size)
    texture.paste(tile, (x, y))
    return texture


def pixels(texture: Image.Image | AtlasRegion, alpha: Literal["straight", "premultiplied"]):
    source = texture.page if isinstance(texture, AtlasRegion) else texture
    if not isinstance(source, Image.Image):
        raise TypeError("texture must be a Pillow image or an AtlasRegion with a Pillow page")
    if isinstance(texture, AtlasRegion):
        image = _unpack(texture)
    else:
        image_size(texture.size)
        image = texture
    if image.mode not in ("RGBA", "RGBa", "La"):
        image = image.convert("RGBA")
    rgba = np.asarray(image, dtype=np.float32) / 255
    if image.mode == "La":
        return rgba[..., [0, 0, 0, 1]]
    if image.mode != "RGBa" and (source.mode != "RGBA" or alpha == "straight"):
        rgba[..., :3] *= rgba[..., 3:]
    return rgba
