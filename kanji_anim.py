from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

try:
    from svgpathtools import parse_path
    _HAS_SVG = True
except ImportError:
    _HAS_SVG = False
    print("[warn] svgpathtools not installed — install it for KanjiVG stroke animation")

_CACHE_DIR = Path(__file__).parent / ".cache/kanjivg"
_KANJIVG_URL = "https://raw.githubusercontent.com/KanjiVG/kanjivg/master/kanji/{cp:05x}.svg"
_STROKE_ID_RE = re.compile(r"kvg:[0-9a-f]+-s\d+$")

# A4 @ 300 dpi
A4_W, A4_H = 2480, 3508

_CELL_FRAC = 0.5   # one cell = 50% of canvas width
_SAMPLE_PTS = 10    # points sampled per stroke path


def _fetch_svg(char: str) -> bytes | None:
    cp = ord(char)
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = _CACHE_DIR / f"{cp:05x}.svg"
    if cached.exists():
        return cached.read_bytes()
    url = _KANJIVG_URL.format(cp=cp)
    try:
        with urllib.request.urlopen(url, timeout=8) as r:
            data = r.read()
        cached.write_bytes(data)
        return data
    except Exception as e:
        print(f"[kanji] KanjiVG fetch failed for U+{cp:04X}: {e}")
        return None


def _parse_strokes(svg_bytes: bytes) -> list[str]:
    """Return path `d` strings in stroke order from a KanjiVG SVG."""
    root = ET.fromstring(svg_bytes)
    strokes: list[tuple[int, str]] = []
    for el in root.iter():
        el_id = el.get("id", "")
        if _STROKE_ID_RE.match(el_id) and (el.tag.endswith("}path") or el.tag == "path"):
            d = el.get("d", "")
            if not d:
                continue
            num = int(el_id.rsplit("-s", 1)[-1])
            strokes.append((num, d))
    strokes.sort(key=lambda x: x[0])
    return [d for _, d in strokes]


def _sample_path(d: str) -> list[tuple[float, float]]:
    """Sample _SAMPLE_PTS equidistant points along an SVG path."""
    if not _HAS_SVG:
        return []
    try:
        path = parse_path(d)
        length = 0.0
        try:
            length = path.length() or 0.0
            use_arclength = 0 < length < float("inf")
        except Exception:
            use_arclength = False
        pts = []
        for i in range(_SAMPLE_PTS):
            t = i / (_SAMPLE_PTS - 1)
            try:
                if use_arclength:
                    # Arc-length sampling: clamp to avoid floating-point overshoot
                    pt = path.point(path.ilength(min(length * t, length)))
                else:
                    pt = path.point(t)
            except Exception:
                # ilength() failed for this point — fall back to parameter space
                try:
                    pt = path.point(t)
                except Exception:
                    continue  # skip this sample; keep the others
            pts.append((pt.real, pt.imag))
        return pts if len(pts) >= 2 else []
    except Exception:
        return []


def fetch_char_strokes(char: str) -> list[list[tuple[float, float]]]:
    """
    Returns a list of strokes for `char`, each stroke = list of (x,y) in KanjiVG's
    109×109 coordinate space. Returns [] if the character has no KanjiVG data.
    """
    svg = _fetch_svg(char)
    if svg is None:
        return []
    d_list = _parse_strokes(svg)
    if not d_list:
        return []
    return [pts for d in d_list if (pts := _sample_path(d))]


def render_frame(
    chars: str,
    chars_strokes: list[list[list[tuple[float, float]]]],
    n_complete_global: int,
    partial_progress: float,
    canvas_size: tuple[int, int] = (A4_W, A4_H),
) -> Image.Image:
    """
    Render one animation frame onto a white A4 canvas.

    All chars share a fixed box: width = 2 * cell_size, height = cell_size, centred.
    Chars without KanjiVG data are silently skipped (cell left blank).
    """
    img = Image.new("RGB", canvas_size, (255, 255, 255))
    draw = ImageDraw.Draw(img)

    cw, ch = canvas_size
    n_chars = max(1, len(chars))
    cell_size = int(cw * _CELL_FRAC)
    box_w = cell_size
    box_h = min(cell_size * 2, ch)  # never taller than the canvas

    # Largest square cell that fits both vertically (box_h / n) and horizontally (box_w)
    char_size = min(box_h // n_chars, box_w)
    scale = char_size / 109.0

    box_x = (cw - box_w) // 2
    stack_h = n_chars * char_size
    box_y = (ch - stack_h) // 2
    char_ox_base = box_x + (box_w - char_size) // 2  # centre each char in the column

    pen_w = max(3, int(char_size / 28))

    global_idx = 0
    for ci, (_, strokes) in enumerate(zip(chars, chars_strokes)):
        if not strokes:
            continue  # no KanjiVG data — leave cell blank
        char_ox = char_ox_base
        char_oy = box_y + ci * char_size
        for stroke_pts in strokes:
            if global_idx < n_complete_global:
                _draw_stroke(draw, stroke_pts, char_ox, char_oy, scale, pen_w, 1.0)
            elif global_idx == n_complete_global:
                _draw_stroke(draw, stroke_pts, char_ox, char_oy, scale, pen_w, partial_progress)
            global_idx += 1

    return img


def _draw_stroke(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    ox: float,
    oy: float,
    scale: float,
    pen_w: int,
    progress: float,
) -> None:
    if not pts or progress <= 0:
        return
    end = max(2, int(len(pts) * progress))
    screen_pts = [(ox + x * scale, oy + y * scale) for x, y in pts[:end]]
    if len(screen_pts) < 2:
        x, y = screen_pts[0]
        r = pen_w // 2
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(0, 0, 0))
        return
    draw.line(screen_pts, fill=(0, 0, 0), width=pen_w, joint="curve")


class KanjiAnimator:
    TICKS_PER_STROKE = 10
    HOLD_TICKS = 60

    def __init__(
        self,
        chars: str,
        chars_strokes: list[list[list[tuple[float, float]]]],
        canvas_size: tuple[int, int] = (A4_W, A4_H),
    ) -> None:
        self._chars = chars
        self._chars_strokes = chars_strokes
        self._canvas_size = canvas_size
        self._total_strokes = sum(len(s) for s in chars_strokes)
        self._tick_count = 0
        self._done = False
        blank = Image.new("RGB", canvas_size, (255, 255, 255))
        self._last_frame: Image.Image = blank

    @property
    def done(self) -> bool:
        return self._done

    def tick(self) -> Image.Image:
        total_anim_ticks = self._total_strokes * self.TICKS_PER_STROKE

        if self._tick_count >= total_anim_ticks + self.HOLD_TICKS:
            self._done = True
            return self._last_frame

        if self._tick_count >= total_anim_ticks:
            if self._tick_count == total_anim_ticks:
                # Render a definitive complete frame so the last stroke is always
                # fully drawn even if any animation tick was skipped or dropped.
                self._last_frame = render_frame(
                    self._chars, self._chars_strokes,
                    self._total_strokes, 1.0, self._canvas_size,
                )
            self._tick_count += 1
            return self._last_frame

        n_complete = self._tick_count // self.TICKS_PER_STROKE
        tick_in_stroke = self._tick_count % self.TICKS_PER_STROKE
        # Square-root easing: first tick draws ~24% of the stroke (not 6%),
        # so short opening hooks are visible immediately.
        partial = ((tick_in_stroke + 1) / self.TICKS_PER_STROKE) ** 0.5

        frame = render_frame(
            self._chars,
            self._chars_strokes,
            n_complete,
            partial,
            self._canvas_size,
        )
        self._last_frame = frame
        self._tick_count += 1
        return frame
