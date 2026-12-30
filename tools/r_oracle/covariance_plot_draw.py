"""Compare SVG marks from the public Julia calls to pinned ggplot layers."""

import csv
from math import isclose
from pathlib import Path
import sys
from xml.etree import ElementTree


def layer(reference, name, index):
    with (reference / f"{name}-layer-{index}.csv").open() as source:
        return list(csv.DictReader(source))


def panels(svg, name):
    root = ElementTree.parse(svg / f"{name}.svg").getroot()
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    return [node for node in root.iter() if node.get("class") == "covariance-panel"]


def marks(panel, category):
    return [node for node in panel if node.get("class") == f"covariance-{category}"]


def value(panel, x, y, *, digits=12):
    x, y = float(x), float(y)
    xy = ((x - float(panel.get("data-zero-x"))) / float(panel.get("data-x-scale")),
          (float(panel.get("data-zero-y")) - y) / float(panel.get("data-y-scale")))
    return xy if digits is None else tuple(round(v, digits) for v in xy)


def vertices(panel, mark, *, digits=12):
    return [value(panel, *point.split(","), digits=digits) for point in mark.get("points").split()]


def in_panel(rows, panel):
    return [row for row in rows if row["PANEL"] == panel.get("data-panel")]


def values_from_reference(rows, *fields):
    return [tuple(round(float(row[field]), 12) for field in fields) for row in rows]


def check_forest(svg, reference, name):
    for panel in panels(svg, name):
        intervals = in_panel(layer(reference, name, 2), panel)
        actual = [(value(panel, mark.get("x1"), mark.get("y1")),
                   value(panel, mark.get("x2"), mark.get("y2")))
                  for mark in marks(panel, "interval")]
        assert actual == [(start, end) for start, end in zip(
            values_from_reference(intervals, "x", "y"),
            values_from_reference(intervals, "xend", "yend"))]
        points = in_panel(layer(reference, name, 3) + layer(reference, name, 4), panel)
        drawn = {(value(panel, mark.get("cx"), mark.get("cy")), mark.get("fill"))
                 for mark in marks(panel, "point")}
        assert drawn == {(xy, row["fill"]) for xy, row in zip(
            values_from_reference(points, "x", "y"), points)}


def check_eyes(svg, reference):
    for panel in panels(svg, "eyes"):
        rows = in_panel(layer(reference, "eyes", 2), panel)
        assert len(rows) == 200
        eye, = marks(panel, "eye")
        top = values_from_reference(rows, "x", "ymax")
        bottom = values_from_reference(rows, "x", "ymin")
        assert vertices(panel, eye) == top + bottom[::-1]
        assert eye.get("fill") == rows[0]["fill"]
        points = in_panel(layer(reference, "eyes", 3) + layer(reference, "eyes", 4), panel)
        assert {value(panel, m.get("cx"), m.get("cy")) for m in marks(panel, "point")} == set(
            values_from_reference(points, "x", "y"))


def check_heatmap(svg, reference):
    for panel in panels(svg, "matrix"):
        cells = in_panel(layer(reference, "matrix", 1), panel)
        actual = [value(panel, float(m.get("x")) + float(m.get("width")) / 2,
                        float(m.get("y")) + float(m.get("height")) / 2)
                  for m in marks(panel, "tile")]
        assert actual == values_from_reference(cells, "x", "y")
        labels = in_panel(layer(reference, "matrix", 2), panel)
        assert [(value(panel, m.get("x"), m.get("y")), m.text)
                for m in marks(panel, "cell-label")] == [
                    (xy, r["label"]) for xy, r in zip(values_from_reference(labels, "x", "y"), labels)]


def check_ellipses(svg, reference):
    for panel in panels(svg, "ellipse"):
        rows = in_panel(layer(reference, "ellipse", 2), panel)
        ellipses = marks(panel, "ellipse")
        assert len(rows) == 80 * len(ellipses)
        actual = [v for graphic in ellipses for v in vertices(panel, graphic, digits=None)]
        expected = [(float(row["x"]), float(row["y"])) for row in rows]
        assert all(isclose(ax, rx, rel_tol=0, abs_tol=2e-13)
                   and isclose(ay, ry, rel_tol=0, abs_tol=2e-13)
                   for (ax, ay), (rx, ry) in zip(actual, expected, strict=True))
        assert [graphic.get("stroke") for graphic in ellipses] == [
            r["colour"] for r in rows[::80]]
        stars = in_panel(layer(reference, "ellipse", 4), panel)
        assert [(value(panel, m.get("x"), m.get("y")), m.text)
                for m in marks(panel, "star")] == [
                    (xy, r["label"]) for xy, r in zip(values_from_reference(stars, "x", "y"), stars)]


def main():
    reference, svg = map(Path, sys.argv[1:])
    for name in ("forest", "correlation", "eyes", "matrix", "ellipse"):
        with (reference / f"{name}-panels.csv").open() as source:
            expected_panels = [row["PANEL"] for row in csv.DictReader(source)]
        assert [node.get("data-panel") for node in panels(svg, name)] == expected_panels, name
    check_forest(svg, reference, "forest")
    check_forest(svg, reference, "correlation")
    check_eyes(svg, reference)
    check_heatmap(svg, reference)
    check_ellipses(svg, reference)
    print("Five SVG modes match the pinned R drawn coordinates, interval states, labels and stars.")


if __name__ == "__main__":
    main()
