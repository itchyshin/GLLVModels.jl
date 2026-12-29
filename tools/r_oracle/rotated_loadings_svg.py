"""Check actual SVG marks against the pinned ggplot tile layout."""
import csv
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

ns = {"svg": "http://www.w3.org/2000/svg"}
julia, oracle = map(Path, sys.argv[1:3])


def table(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def nodes(root, tag, css_class):
    return root.findall(f".//svg:{tag}[@class='{css_class}']", ns)


def rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


for name in ("dominant", "abs_loading", "trait", "facets", "combined", "hidden", "fit"):
    figure = ET.parse(julia / f"{name}-julia.svg").getroot()
    tiles = table(oracle / f"{name}-tiles.tsv")
    axes = table(oracle / f"{name}-axes.tsv")
    labels_file = oracle / f"{name}-labels.tsv"
    labels = table(labels_file) if labels_file.exists() else []
    for panel in nodes(figure, "g", "loading-panel"):
        number = panel.attrib["data-panel"]
        x_ticks = nodes(panel, "text", "axis-label")
        y_ticks = nodes(panel, "text", "response-label")
        assert [x.text for x in x_ticks] == [a["label"] for a in axes if a["axis"] == "x"]
        assert [y.text for y in y_ticks] == [a["label"] for a in axes if a["axis"] == "y"]
        rectangles = nodes(panel, "rect", "loading-tile")
        expected = [tile for tile in tiles if tile["PANEL"] == number]
        assert len(rectangles) == len(expected)
        values = nodes(panel, "text", "loading-value")
        expected_labels = [label for label in labels if label["PANEL"] == number]
        assert len(values) == len(expected_labels)
        for rect, tile in zip(rectangles, expected):
            x = int(tile["x"]) - 1
            y = int(tile["y"]) - 1
            attr = rect.attrib
            assert float(attr["x"]) + float(attr["width"]) / 2 == float(x_ticks[x].attrib["x"])
            assert float(attr["y"]) + float(attr["height"]) / 2 + 4 == float(y_ticks[y].attrib["y"])
            assert max(abs(a - b) for a, b in zip(rgb(attr["fill"]), rgb(tile["fill"]))) <= 1
        for value, label in zip(values, expected_labels):
            x = int(label["x"]) - 1
            y = int(label["y"]) - 1
            assert float(value.attrib["x"]) == float(x_ticks[x].attrib["x"])
            assert float(value.attrib["y"]) == float(y_ticks[y].attrib["y"])
            assert value.attrib["fill"] == label["colour"]
            assert value.text == label["label"]

print("Seven Julia SVGs match the pinned panel, tick, tile and value-label geometry.")
