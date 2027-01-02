"""Read a PDF page in the order a person would.

A PDF stores letters with positions, not sentences. Two things can go wrong when the
letters are put back together, and both happened with the first KIDs of new providers:

  * Two columns. Reading straight across the page mixes the lines of both columns
    ("The Fund is a sub-fund of Vanguard Funds plc The Fund may use derivatives ...").
  * Lost spaces. Some files contain no space characters, only small gaps. If the gap is
    smaller than expected, words are glued together ("Thisdocumentprovidesyou").

How columns are found:
  1. Cut the page into bands at the headings that always run over the full page width
     ("What are the costs?"). A column never continues across such a heading.
  2. In each band, look near the middle of the page for a vertical white strip ("gutter").
  3. Tables have white strips too. So both sides must be mostly filled with text, as
     running text is; the cells of a table are mostly empty.
  4. If all of that holds, read the left column first, then the right one.

A page with neither problem is read exactly as before.
"""

from __future__ import annotations

import re
from collections.abc import Callable

GLUED_WORD = 25  # letters; hardly any English word is this long
GLUED_SHARE = 0.02  # a page where more than 2% of the words are longer has lost its spaces
NARROW_GAP = 1.0  # points; then a smaller gap counts as a space (the default is 3)
MIN_COLUMN_HEIGHT = 40  # points, about 4 lines
MIN_FILLED = 0.6  # share of the column width covered by words, for a well-filled line
GUTTER = 4  # points: width of the white strip
_RISK_SCALE = re.compile(r"1 2 3 4 5 6 7|Lower risk Higher risk", re.IGNORECASE)


def _spacing(page) -> dict:
    words = [w["text"] for w in page.extract_words()]
    glued = [w for w in words if len(w) > GLUED_WORD and not re.search(r"[/.@]\w", w[5:])]
    return {"x_tolerance": NARROW_GAP} if len(glued) > GLUED_SHARE * len(words) else {}


def _lines(words: list[dict]) -> list[list[dict]]:
    """Group words that stand on the same line."""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _filled(words: list[dict], width: float) -> float:
    """How much of the column width the words cover, in a well-filled line: 7 in 10 lines
    cover less. The risk scale is a drawing with few words, but as wide as its column."""

    def share(line: list[dict]) -> float:
        if _RISK_SCALE.fullmatch(" ".join(w["text"] for w in line)):
            return 1.0
        return sum(w["x1"] - w["x0"] for w in line) / width

    shares = sorted(share(line) for line in _lines(words))
    return shares[int(0.7 * (len(shares) - 1))]


def _find_columns(words: list[dict], left: float, right: float):
    """The tallest two-column area among these words: (height, top, bottom, x) or None."""
    best = None
    width = right - left
    for step in range(40, 61):
        x = left + width * step / 100
        # Words across the strip interrupt the columns.
        crossing = [w for w in words if w["x0"] < x + GUTTER / 2 and w["x1"] > x - GUTTER / 2]
        edges = sorted({(w["top"], w["bottom"]) for w in crossing})
        tops = [min(w["top"] for w in words) - 1] + [b for _, b in edges]
        bottoms = [t for t, _ in edges] + [max(w["bottom"] for w in words) + 1]
        for top, bottom in zip(tops, bottoms, strict=True):
            inside = [w for w in words if top <= (w["top"] + w["bottom"]) / 2 <= bottom]
            sides = ([w for w in inside if w["x1"] <= x], [w for w in inside if w["x0"] >= x])
            if not all(sides):
                continue
            height = min(s[-1]["bottom"] - s[0]["top"] for s in sides)
            if height < MIN_COLUMN_HEIGHT or (best and height <= best[0]):
                continue
            if _filled(sides[0], x - left) < MIN_FILLED or _filled(sides[1], right - x) < MIN_FILLED:
                continue
            best = (height, top, bottom, x)
    return best


def page_text(page, is_full_width_heading: Callable[[str], bool]) -> str:
    """The text of one pdfplumber page, in reading order."""
    spacing = _spacing(page)
    words = page.extract_words(**spacing)
    if not words:
        return ""
    left, right = min(w["x0"] for w in words), max(w["x1"] for w in words)

    bands: list[list[dict]] = [[]]
    for line in _lines(words):
        if is_full_width_heading(" ".join(w["text"] for w in line)):
            bands.append([])
        bands[-1].extend(line)

    areas: list[tuple[float, float, float, float]] = []  # left, top, right, bottom
    has_columns = False

    def add(band: list[dict]) -> None:
        nonlocal has_columns
        if not band:
            return
        top, bottom = min(w["top"] for w in band) - 1, max(w["bottom"] for w in band) + 1
        found = _find_columns(band, left, right)
        if not found:
            areas.append((0, top, page.width, bottom))
            return
        has_columns = True
        _, c_top, c_bottom, x = found

        def middle(w):
            return (w["top"] + w["bottom"]) / 2

        add([w for w in band if middle(w) < c_top])
        areas.append((0, c_top, x, c_bottom))
        areas.append((x, c_top, page.width, c_bottom))
        add([w for w in band if middle(w) > c_bottom])

    for band in bands:
        add(band)
    if not has_columns:
        return page.extract_text(**spacing) or ""

    def read(area) -> str:
        x0, top, x1, bottom = area

        def inside(obj) -> bool:
            return (
                obj["object_type"] == "char"
                and x0 <= (obj["x0"] + obj["x1"]) / 2 < x1
                and top <= (obj["top"] + obj["bottom"]) / 2 < bottom
            )

        return page.filter(inside).extract_text(**spacing) or ""

    return "\n".join(t for t in map(read, areas) if t)
