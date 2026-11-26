"""Draw two textured meshes using a generated atlas."""
import argparse
from pathlib import Path

from PIL import Image

from uvraster import AtlasRegion, Mesh, rasterize


def example():
    tile = Image.new("RGBA", (3, 2))
    tile.putdata([
        (30, 100, 190, 255), (40, 180, 195, 255), (255, 225, 120, 255),
        (75, 50, 150, 255), (215, 85, 140, 255), (250, 125, 75, 180),
    ])
    page = Image.new("RGBA", (8, 8))
    page.paste(tile.transpose(Image.Transpose.ROTATE_90), (2, 1))
    region = AtlasRegion(page, (2, 1, 4, 4), rotated_ccw=True)
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    faces = [(0, 1, 2), (0, 2, 3)]
    base = Mesh(region, [(12, 30), (132, 12), (148, 100), (24, 108)], uv, faces)
    overlay = Mesh(
        region, [(68, 24), (170, 54), (148, 118), (48, 92)], uv, faces,
        tint=(1, 0.8, 1, 0.65), blend="screen",
        clip=[(60, 40), (162, 42), (142, 110), (52, 95)],
    )
    return rasterize([base, overlay], (180, 128))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination PNG path")
    example().save(parser.parse_args().output, format="PNG")
