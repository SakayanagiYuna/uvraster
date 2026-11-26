# uvraster

Render textured 2D triangle meshes to an RGBA Pillow image on the CPU. Supply vertices, UV coordinates, triangle indices and a Pillow image for each draw. Meshes can share textures or select rotated and trimmed pieces of a texture atlas.

## Install

Requires Python 3.10 or newer, NumPy and Pillow. To install a published release, run:

```sh
python -m pip install uvraster
```

For a source checkout, run this command in the directory containing `pyproject.toml`.

```sh
python -m pip install .
```

To install a locally built wheel, pass its file path to pip, for example
`python -m pip install ./dist/uvraster-0.1.0-py3-none-any.whl`.

## Draw a quad

```python
from PIL import Image
from uvraster import Mesh, rasterize

texture = Image.new("RGBA", (2, 2))
texture.putdata([
    (250, 90, 60, 255), (255, 205, 90, 255),
    (60, 90, 180, 255), (80, 200, 190, 128),
])
quad = Mesh(
    texture=texture,
    vertices=[(8, 8), (56, 8), (56, 56), (8, 56)],
    uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
    triangles=[(0, 1, 2), (0, 2, 3)],
)
image = rasterize([quad], size=(64, 64))
image.save("quad.png")
```

`rasterize(meshes, size, *, texture_alpha="straight")` draws onto a transparent canvas in input order. `size` is the output width and height in pixels. Vertices and clip polygons use pixel coordinates with a top-left origin and positive Y downward. The center of the top-left pixel is at `(0.5, 0.5)`. Transform world coordinates to canvas coordinates before drawing. The viewport crops out-of-bounds triangles.

Each vertex has one normalized `(u, v)` pair. UV `(0, 0)` is the top-left edge of the original texture and `(1, 1)` is the bottom-right edge. Sampling is bilinear and clamps at the edges. Vertices, UVs, clip points and tint accept real numeric sequences or arrays. Triangle indices must be nonnegative integers referencing the mesh's vertices. An empty triangle list draws nothing.

Triangle coverage uses the top-left rule at each pixel center. Top and left edges include centers on the edge. Bottom and right edges exclude them. Two adjacent triangles share each boundary sample exactly once, even across separate meshes or opposite winding orders. A nonzero-area triangle can cover a sample however small the triangle is. Collinear vertices contribute no samples. Within a single mesh, the last triangle covering an overlapping interior supplies the color.

## Atlas regions

Pass an `AtlasRegion` as the mesh's `texture`. Its `box` is a Pillow crop box in atlas-page coordinates with exclusive right and bottom edges. Set `rotated_ccw=True` when the tile was stored a quarter turn counterclockwise. `original_size` and `offset` restore transparent trim to its unpacked orientation. The offset measures from the original texture's top-left corner to the upright tile's top-left corner.

```python
from PIL import Image
from uvraster import AtlasRegion

# A 12 × 8 upright tile occupies 8 × 12 pixels in the atlas.
region = AtlasRegion(
    page=Image.new("RGBA", (32, 32), "orange"),
    box=(4, 5, 12, 17),
    rotated_ccw=True,
    original_size=(20, 18),
    offset=(3, 6),
)
```

## Color and clipping

- `tint=(r, g, b, a)` multiplies channels using factors in `[0, 1]`. Opacity scales the premultiplied color with alpha.
- `clip` accepts one polygon in canvas coordinates. Its coverage mask has hard edges.
- `blend` accepts `"normal"`, `"add"`, `"multiply"` and `"screen"`. Additive blending adds premultiplied colors, caps each at one, and keeps the greater alpha. The other modes use source-over alpha.
- Pillow's native premultiplied `RGBa` and `La` modes carry their own alpha convention. The renderer reads their premultiplied samples directly, including within atlas regions. For `RGBA` textures, `texture_alpha="straight"` is the default. Set `texture_alpha="premultiplied"` when the RGB bytes in those textures already include opacity. Other Pillow modes convert to straight RGBA.
- Interpolation and compositing use premultiplied channels. The output is 8-bit straight RGBA. Channel values are clamped, multiplied by 255 and rounded to the nearest integer, with half-way ties rounded to even. A pixel whose resulting alpha is zero has zero RGB.

The renderer allocates one floating-point canvas and a layer for the visible extent of the vertices referenced by each mesh. Sampled textures are cached for the duration of a call. Canvas and unpacked texture dimensions must be positive integers. Each area is capped at 64 × 1,048,576 pixels, inclusive. This permits an 8192 × 8192 image and limits each four-channel float32 buffer to 1 GiB. Layers, cached textures and output conversion can require additional memory.

## Run the sample and tests

With the package installed, run these commands from the checkout:

```sh
python examples/draw.py mesh.png
python -m unittest discover -s tests
```
