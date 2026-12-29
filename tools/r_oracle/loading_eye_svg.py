"""Check the SVG's drawn points, bands and vertices against ggplot layers."""
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

julia, oracle = map(Path, sys.argv[1:])
ns = {"svg": "http://www.w3.org/2000/svg"}


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def nodes(root, tag, css):
    return root.findall(f".//svg:{tag}[@class='{css}']", ns)


for name in ("mixed", "magnitude", "hollow", "fitted", "long-raw", "long-standardized"):
    root = ET.parse(julia / f"{name}.svg").getroot()
    lo, hi, bins = map(float, (julia / f"{name}-limits.tsv").read_text().split())
    points = read_rows(oracle / f"{name}-GeomPoint.tsv")
    bands_file = oracle / f"{name}-GeomRect.tsv"
    bands = read_rows(bands_file) if bands_file.exists() else []
    lenses_file = oracle / f"{name}-GeomPolygon.tsv"
    lenses = defaultdict(list)
    if lenses_file.exists():
        for row in read_rows(lenses_file):
            lenses[row["PANEL"], row["group"]].append(row)
    tol = 3e-5 if name == "fitted" or name.startswith("long-") else 1e-12
    panels = nodes(root, "g", "eye-panel")
    assert len(panels) == len({r["PANEL"] for r in points})
    for panel in panels:
        key = panel.get("data-panel")
        clip = panel.find("svg:svg[@class='eye-viewport']", ns)
        left, top, width, height = (float(clip.get(k)) for k in ("x", "y", "width", "height"))

        def chart_xy(x, y):
            return (left + width * (float(x) - 0.5) / bins,
                    top + height * (hi - float(y)) / (hi - lo))

        def data_xy(x, y):
            return ((float(x) - left) * bins / width + 0.5,
                    hi - (float(y) - top) * (hi - lo) / height)

        expected_points = [r for r in points if r["PANEL"] == key]
        actual_points = nodes(panel, "circle", "loading-estimate")
        assert len(expected_points) == len(actual_points)
        for point, row in zip(actual_points, expected_points):
            x, y = data_xy(point.get("cx"), point.get("cy"))
            assert abs(x - float(row["x"])) < tol and abs(y - float(row["y"])) < tol
            assert point.get("fill") == "white"
            expected_colour = "#808080" if row["colour"] == "grey50" else row["colour"]
            assert point.get("stroke") == expected_colour
        expected_bands = [row for row in bands if row["PANEL"] == key]
        actual_bands = nodes(panel, "rect", "null-band")
        assert len(actual_bands) == len(expected_bands)
        for band, row in zip(actual_bands, expected_bands):
            assert isclose(float(band.get("y")), chart_xy(1, row["ymax"])[1])
            assert isclose(float(band.get("height")),
                           chart_xy(1, row["ymin"])[1] - chart_xy(1, row["ymax"])[1])
        expected_lenses = [rows for (p, _), rows in lenses.items() if p == key]
        actual_lenses = nodes(panel, "polygon", "confidence-lens")
        assert len(expected_lenses) == len(actual_lenses)
        for polygon in actual_lenses:
            coords = [data_xy(*p.split(",")) for p in polygon.get("points").split()]
            matching = [
                rows for rows in expected_lenses
                if len(rows) == len(coords) and polygon.get("fill") == rows[0]["fill"]
                and all(abs(x - float(r["x"])) < tol and abs(y - float(r["y"])) < tol
                        for (x, y), r in zip(coords, rows))
            ]
            assert len(matching) == 1
            expected_lenses.remove(matching[0])
        assert not expected_lenses

print("Six rendered SVGs match the R point, band and polygon geometry.")
