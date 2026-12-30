"""Compare Julia SVG paths and fitted practical ranges to the pinned R figures."""

from math import hypot, isclose, sqrt
from pathlib import Path
import sys
from xml.etree import ElementTree as XML


def read(path):
    return [tuple(map(float, row.split())) for row in path.read_text().splitlines()]


def node(figure, label):
    item, = [element for element in figure.iter() if element.get("class") == f"anisotropy-{label}"]
    return item


def check_drawing(figure, expected, style):
    panel = node(figure, "panel")
    x0, y0, radius = (float(panel.get(name)) for name in
                      ("data-origin-x", "data-origin-y", "data-radius"))
    path = node(figure, "range")
    pixels = [tuple(map(float, pair.split(","))) for pair in path.get("points").split()]
    normalized = [((x-x0)/radius, (y0-y)/radius) for x, y in pixels]
    assert len(normalized) == len(expected) == 361
    assert all(abs(hypot(x, y) - 1) < 1e-14 for x, y in normalized)
    gap = max(abs(a-b) for p, q in zip(normalized, expected, strict=True)
              for a, b in zip(p, q, strict=True))
    assert gap < 1e-14
    assert node(figure, "x-label").text == "lon"
    assert node(figure, "y-label").text == "lat"
    zero_x, zero_y = node(figure, "zero-x"), node(figure, "zero-y")
    assert all(float(zero_x.get(key)) == x0 for key in ("x1", "x2"))
    assert all(float(zero_y.get(key)) == y0 for key in ("y1", "y2"))
    assert (zero_y.get("stroke-dasharray") != "none") == (style == "base")
    return gap


def main():
    reference, svg = map(Path, sys.argv[1:])
    for kind in ("latent", "indep"):
        (rll, rk, rr), = read(reference / f"{kind}-fit.tsv")
        (jll, jk, jr), = read(svg / f"{kind}-fit.tsv")
        assert all(isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)
                   for a, b in ((rll, jll), (rk, jk), (rr, jr)))
        assert abs(jr-sqrt(8)/jk) < 1e-14
        expected = [(x/rr, y/rr) for x, y, _ in read(reference / f"{kind}-geometry.tsv")]
        for style in ("gg", "base"):
            figure = XML.parse(svg / f"{kind}-{style}.svg").getroot()
            gap = check_drawing(figure, expected, style)
            print(f"{kind} {style}: fitted range gap {abs(rr-jr):.6g}, normalized drawing gap {gap:.6g}")


if __name__ == "__main__":
    main()
