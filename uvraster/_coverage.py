"""Triangle scan conversion at pixel centers using the top-left fill rule."""

import numpy as np


def bounds(points, width, height):
    """Return a clipped half-open pixel box containing all candidate centers."""
    low = np.ceil(points.min(axis=0) - 0.5)
    high = np.floor(points.max(axis=0) - 0.5) + 1
    x0, y0 = np.clip(low, (0, 0), (width, height)).astype(int)
    x1, y1 = np.clip(high, (0, 0), (width, height)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def _edge(start, end, unit):
    dx, dy = end[0] - start[0], end[1] - start[1]
    # E(x, y) = step_x*x + step_y*y + origin, at the center of pixel (x, y).
    origin = dx * (unit // 2 - start[1]) - dy * (unit // 2 - start[0])
    inclusive = dy < 0 or (dy == 0 and dx > 0)
    return -dy * unit, dx * unit, origin, 0 if inclusive else 1


def _triangle_edges(triangle):
    # Binary floats have power-of-two denominators. Keep edge decisions exact on
    # their common grid, including subpixel vertices and half-integer centers.
    ratios = [float(value).as_integer_ratio() for value in triangle.flat]
    unit = max(2, *(d for _, d in ratios))
    scaled = [n * (unit // d) for n, d in ratios]
    a, b, c = zip(scaled[::2], scaled[1::2])
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    sides = ((b, c), (c, a), (a, b))  # Each edge supplies the opposite vertex weight.
    if area < 0:
        sides = ((c, b), (a, c), (b, a))
    return abs(area), [_edge(start, end, unit) for start, end in sides]


def spans(triangle, box):
    """Yield covered row spans and barycentric weights at their first and last centers."""
    area, edges = _triangle_edges(triangle)
    if area == 0:
        return
    x0, y0, x1, y1 = box
    for y in range(y0, y1):
        left, stop = x0, x1
        values = [step_y * y + origin for _, step_y, origin, _ in edges]
        for (step_x, _, _, threshold), value in zip(edges, values):
            # Inclusive edges accept zero. Exclusive edges start at one grid unit.
            if step_x > 0:
                left = max(left, -((value - threshold) // step_x))
            elif step_x < 0:
                stop = min(stop, (value - threshold) // -step_x + 1)
            elif value < threshold:
                stop = left
                break
        if left >= stop:
            continue
        first = [(edge[0] * left + v) / area for edge, v in zip(edges, values)]
        last = [(edge[0] * (stop - 1) + v) / area for edge, v in zip(edges, values)]
        yield y, left, stop, first, last
