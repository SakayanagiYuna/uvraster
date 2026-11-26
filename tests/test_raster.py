from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from uvraster import AtlasRegion, Mesh, rasterize
from uvraster import _raster
from uvraster._texture import image_size


def quad(texture, width, height, origin=(0, 0), **options):
    x, y = origin
    return Mesh(
        texture, [(x, y), (x + width, y), (x + width, y + height), (x, y + height)],
        [(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)], **options,
    )


class RasterTests(unittest.TestCase):
    def test_upright_quad_maps_pixel_centers_to_texel_centers(self):
        texture = Image.new("RGBA", (2, 2))
        texture.putdata([(10, 20, 50, 255), (250, 15, 9, 255),
                         (0, 255, 0, 255), (17, 123, 90, 255)])
        drawn = rasterize([quad(texture, 2, 2, (1, 1))], (4, 4))
        self.assertEqual(drawn.mode, "RGBA")
        self.assertEqual(drawn.getbbox(), (1, 1, 3, 3))
        self.assertEqual(drawn.crop((1, 1, 3, 3)).tobytes(), texture.tobytes())

    def test_bilinear_sampling_premultiplies_before_filtering(self):
        texture = Image.new("RGBA", (2, 1))
        texture.putdata([(255, 0, 0, 255), (0, 255, 0, 0)])
        mesh = quad(texture, 1, 1)
        self.assertEqual(rasterize([mesh], (1, 1)).getpixel((0, 0)), (255, 0, 0, 128))
        premultiplied = texture.copy()
        premultiplied.putpixel((1, 0), (0, 0, 0, 0))
        drawn = rasterize([replace(mesh, texture=premultiplied)], (1, 1),
                          texture_alpha="premultiplied")
        self.assertEqual(drawn.getpixel((0, 0)), (255, 0, 0, 128))
        mesh.uv = [(-2, 3)] * 4
        self.assertEqual(rasterize([mesh], (1, 1)).getpixel((0, 0)), (255, 0, 0, 255))

    def test_atlas_strip_unpacks_into_reading_order(self):
        red, green, blue = (200, 0, 0, 255), (0, 180, 0, 255), (0, 0, 150, 255)
        page = Image.new("RGBA", (3, 3), "white")
        for y, color in enumerate((blue, green, red)):
            page.putpixel((1, y), color)
        region = AtlasRegion(page, (1, 0, 2, 3), True, (4, 2), (1, 1))
        drawn = rasterize([quad(region, 4, 2)], (4, 2))
        self.assertEqual(drawn.getbbox(), (1, 1, 4, 2))
        self.assertEqual([drawn.getpixel((x, 1)) for x in (1, 2, 3)], [red, green, blue])

    def test_native_premultiplied_modes_use_raw_samples(self):
        for mode, pixel, expected in [
            ("RGBa", (64, 32, 16, 128), (128, 64, 32, 128)),
            ("La", (40, 85), (120, 120, 120, 85)),
        ]:
            page = Image.new(mode, (1, 1), pixel)
            region = AtlasRegion(page, (0, 0, 1, 1), True, (2, 2), (0, 1))
            for option in ("straight", "premultiplied"):
                with self.subTest(mode=mode, option=option):
                    direct = rasterize([quad(page, 1, 1)], (1, 1), texture_alpha=option)
                    atlas = rasterize([quad(region, 2, 2)], (2, 2), texture_alpha=option)
                    self.assertEqual(direct.getpixel((0, 0)), expected)
                    self.assertEqual(atlas.getpixel((0, 1)), expected)
                    self.assertEqual(atlas.getbbox(), (0, 1, 1, 2))

    def test_concave_clip_uses_canvas_coordinates(self):
        # A concave, L-shaped window leaves the bottom-right corner uncovered.
        mesh = quad(Image.new("RGBA", (1, 1), "cyan"), 10, 7, origin=(5, 3),
                    clip=[(7, 4), (13, 4), (13, 6), (9, 6), (9, 9), (7, 9)])
        result = rasterize([mesh], (18, 12))
        opaque = {(x, y) for y in range(4, 10) for x in range(7, 14) if y <= 6 or x <= 9}
        visible = set(zip(*np.nonzero(np.asarray(result)[..., 3].T)))
        self.assertEqual(visible, opaque)

    def test_layer_skips_unreferenced_vertices_and_off_canvas_area(self):
        texture = Image.new("RGBA", (1, 1), "white")
        mesh = Mesh(texture, [(-12, 30), (8, 26), (9, 45), (240, 200)],
                    [(0, 0)] * 4, [(0, 1, 2)])
        with patch.object(_raster, "_draw_triangle", wraps=_raster._draw_triangle) as draw:
            rasterize([mesh], (250, 210))
        layer, origin, *_ = draw.call_args.args
        self.assertEqual(origin, (0, 26))
        self.assertEqual(layer.shape, (19, 9, 4))

    def test_tint_and_nearest_even_rounding(self):
        mesh = quad(Image.new("RGBA", (1, 1), (25, 51, 120, 255)), 1, 1,
                    tint=(0.5, 0.5, 0.25, 0.5))
        self.assertEqual(rasterize([mesh], (1, 1)).getpixel((0, 0)), (12, 26, 30, 128))

    def test_identity_sampling_preserves_every_gray_and_nonzero_opacity(self):
        source = np.empty((255, 256, 4), dtype=np.uint8)
        source[..., :3] = np.arange(256)[None, :, None]
        source[..., 3] = np.arange(1, 256)[:, None]
        result = rasterize([quad(Image.fromarray(source), 256, 255)], (256, 255))
        np.testing.assert_array_equal(result, source)

    def test_blend_modes_have_distinct_results(self):
        backdrop = quad(Image.new("RGBA", (1, 1), (80, 120, 160, 255)), 1, 1)
        source = quad(Image.new("RGBA", (1, 1), (200, 100, 50, 255)), 1, 1)
        for mode, expected in {
            "normal": (200, 100, 50), "add": (255, 220, 210),
            "multiply": (62, 47, 31), "screen": (217, 172, 178),
        }.items():
            with self.subTest(mode=mode):
                pixel = rasterize([backdrop, replace(source, blend=mode)], (1, 1)).getpixel((0, 0))
                np.testing.assert_allclose(pixel, (*expected, 255), atol=1)
        red = quad(Image.new("RGBA", (1, 1), (255, 0, 0, 128)), 1, 1)
        green = quad(Image.new("RGBA", (1, 1), (0, 255, 0, 128)), 1, 1, blend="add")
        self.assertEqual(rasterize([red, green], (1, 1)).getpixel((0, 0)), (255, 255, 0, 128))

    def test_adjacent_draws_have_one_owner_for_each_pixel_center(self):
        upper = quad(Image.new("RGBA", (1, 1), (255, 0, 0, 128)), 5, 5)
        lower = replace(upper, texture=Image.new("RGBA", (1, 1), (0, 0, 255, 128)))
        red, blue = upper.texture.getpixel((0, 0)), lower.texture.getpixel((0, 0))
        expected = np.array([[red if x >= y else blue for x in range(5)] for y in range(5)])
        for i, j, backwards in product((1, -1), (1, -1), (False, True)):
            meshes = [replace(upper, triangles=[(0, 1, 2)[::i]]),
                      replace(lower, triangles=[(0, 2, 3)[::j]])]
            with self.subTest(i=i, j=j, backwards=backwards):
                np.testing.assert_array_equal(rasterize(reversed(meshes) if backwards else meshes,
                                                        (5, 5)), expected)

    def test_horizontal_and_vertical_edges_use_the_top_left_rule(self):
        mesh = quad(Image.new("RGBA", (1, 1), "white"), 2, 2, (1.5, 2.5))
        self.assertEqual(rasterize([mesh], (6, 6)).getbbox(), (1, 2, 3, 4))

    def test_distant_vertices_preserve_the_diagonal_through_the_viewport(self):
        for span in (10, 10**7, 1e170):
            mesh = Mesh(Image.new("RGBA", (1, 1), "white"),
                        [(-span, -span), (span, span), (span, -span)],
                        [(0, 0)] * 3, [(0, 1, 2)])
            with self.subTest(span=span):
                diagonal = np.asarray(rasterize([mesh], (5, 5)))[..., 3]
                np.testing.assert_array_equal(diagonal, np.triu(np.full((5, 5), 255)))

    def test_subpixel_triangle_can_cover_a_center(self):
        d = 2.0 ** -38
        cx, cy = 12.5, 31.5
        mesh = Mesh(Image.new("RGBA", (1, 1), "white"),
                    [(cx - d, cy - d), (cx + d, cy - d), (cx, cy + d)],
                    [(0, 0)] * 3, [(0, 1, 2)])
        self.assertEqual(rasterize([mesh], (60, 40)).getbbox(), (12, 31, 13, 32))
        collinear = replace(mesh, vertices=[(cx - d, cy), (cx, cy), (cx + d, cy)])
        self.assertIsNone(rasterize([collinear], (60, 40)).getbbox())

    def test_empty_geometry_accepts_lists_and_arrays(self):
        mesh = quad(Image.new("RGBA", (1, 1)), 2, 2)
        for empty in ([], np.empty((0, 3), dtype=int)):
            with self.subTest(shape=np.shape(empty)):
                self.assertIsNone(rasterize([replace(mesh, triangles=empty)], (2, 2)).getbbox())
                self.assertIsNone(rasterize([Mesh(mesh.texture, [], [], empty)], (2, 2)).getbbox())

    def test_negligible_alpha_has_no_hidden_color(self):
        texture = Image.new("RGBA", (1, 1), (96, 162, 182, 255))
        for opacity in (0, 1e-12, 1e-8):
            with self.subTest(opacity=opacity):
                mesh = quad(texture, 1, 1, tint=(1, 1, 1, opacity))
                self.assertEqual(rasterize([mesh], (1, 1)).getpixel((0, 0)), (0, 0, 0, 0))

    def test_invalid_inputs(self):
        mesh = quad(Image.new("RGBA", (1, 1)), 2, 2)
        invalid_meshes = [
            replace(mesh, triangles=[(0, -1, 2)]), replace(mesh, triangles=[(0.5, 1, 2)]),
            replace(mesh, uv=[(0, 0)]), replace(mesh, vertices=[(float("nan"), 0)] * 4),
            replace(mesh, tint=(1, 1, 1, 2)), replace(mesh, blend="unknown"),
            replace(mesh, clip=[(0, 0), (1, 1)]),
            replace(mesh, texture=AtlasRegion(mesh.texture, (0, 0, 2, 1))),
            replace(mesh, texture=AtlasRegion(mesh.texture, (0, 0, 1, 1), offset=(1, 0))),
            replace(mesh, texture=AtlasRegion(mesh.texture, (0, 0, 1, 1), rotated_ccw="false")),
        ]
        for invalid in invalid_meshes:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rasterize([invalid], (2, 2))
        for size in [(0, 1), (1.5, 2)]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                rasterize([], size)
        with self.assertRaises(ValueError):
            rasterize([], (1, 1), texture_alpha="unknown")

    def test_complex_attributes_are_rejected_before_conversion(self):
        mesh = quad(Image.new("RGBA", (1, 1)), 3, 3)
        for name, base in (("vertices", mesh.vertices), ("uv", mesh.uv), ("clip", mesh.vertices),
                           ("tint", mesh.tint), ("triangles", mesh.triangles)):
            values = np.asarray(base, dtype=complex) + 2j
            with self.subTest(attribute=name), self.assertRaises(ValueError):
                rasterize([replace(mesh, **{name: values})], (3, 3))

    def test_pixel_limit_applies_before_canvas_and_atlas_allocation(self):
        self.assertEqual(image_size((8192, 8192)), (8192, 8192))
        with self.assertRaises(ValueError):
            rasterize([], (8192, 8193))
        region = AtlasRegion(Image.new("RGBA", (1, 1)), (0, 0, 1, 1),
                             original_size=(2**26 + 1, 1))
        with self.assertRaises(ValueError):
            rasterize([quad(region, 1, 1)], (1, 1))


if __name__ == "__main__":
    unittest.main()
