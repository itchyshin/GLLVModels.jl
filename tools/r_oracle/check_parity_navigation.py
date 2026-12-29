"""Verify that rendered Julia site navigation reaches the paired examples."""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from check_reader_surface import makedocs_route_paths

ROOT = TOOLS.parent
PARITY = Path("gllvmtmb-parity.html")
TRAINING = "Recover-the-fitted-training-frame-and-terms"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.navigation = set()
        self.nav_depth = 0
        self.text = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        if tag in ("nav", "aside"):
            self.nav_depth += 1
        props = dict(attrs)
        if "id" in props:
            self.ids.add(props["id"])
        if tag == "a" and "href" in props:
            self.links.add(props["href"])
            if self.nav_depth:
                self.navigation.add(props["href"])

    def handle_endtag(self, tag):
        if tag in ("nav", "aside"):
            self.nav_depth -= 1

    def handle_data(self, data):
        self.text.append(data)


def site_target(href, origin, base):
    """Resolve a VitePress link relative to its configured base."""
    url = urlsplit(urljoin(base + origin.as_posix(), href))
    if url.netloc or url.scheme or not url.path.startswith(base):
        return None
    path = Path(unquote(url.path.removeprefix(base)) or "index.html")
    if not path.suffix:
        path = path.with_suffix(".html")
    return path, unquote(url.fragment)


def verify(site, config):
    source = config.read_text(encoding="utf-8")
    bases = set(re.findall(r"^\s*base:\s*['\"]([^'\"]+)['\"]", source, re.MULTILINE))
    if len(bases) != 1:
        raise ValueError(f"Expected one rendered URL base, got {sorted(bases)}.")
    base = bases.pop()
    index = Path("index.html")
    home = Page(site / index)
    navigation = {
        target[0] for href in home.navigation
        if (target := site_target(href, index, base))
    }
    expected = {path.with_suffix(".html") for path in makedocs_route_paths(ROOT / "docs/make.jl")}
    for page in sorted(expected):
        if page not in navigation or not (site / page).is_file():
            raise ValueError(f"Navigation does not reach {page}.")

    bridge = Path("choose-r-julia-bridge.html")
    bridge_targets = {site_target(href, bridge, base) for href in Page(site / bridge).links}
    parity = Page(site / PARITY)
    if (PARITY, TRAINING) not in bridge_targets or TRAINING not in parity.ids:
        raise ValueError("Coming from R does not reach the fitted training-frame example.")
    reference = " ".join(Page(site / "api.html").text)
    for spelling in ("modelframe", "modelmatrix", "keep_data", "terms"):
        if spelling not in reference:
            raise ValueError(f"The rendered API reference is missing {spelling}.")
    print(f"PASS R–Julia navigation: {len(expected)} pages, base {base!r}, fitted-frame link and API.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
