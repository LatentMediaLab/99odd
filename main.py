from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import pathlib
import queue
import threading
from enum import Enum, auto

import anthropic
import sounddevice as sd
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from clap import CLAP_INPUT, ClapRitual
from display import DisplayManager
from generate import get_kanji
from kanji_anim import A4_H, A4_W, KanjiAnimator, fetch_char_strokes

load_dotenv("venv/venv")

try:
    import arabic_reshaper
    from bidi.algorithm import get_display as _bidi_display
    def _shape_arabic(text: str) -> str:
        return _bidi_display(arabic_reshaper.reshape(text))
except ImportError:
    def _shape_arabic(text: str) -> str:  # type: ignore[misc]
        return text

_NAMES: list[dict[str, str]] = json.loads(
    (pathlib.Path(__file__).parent / "names.json").read_text(encoding="utf-8")
)
_TOTAL = len(_NAMES)
_PREFETCH_AHEAD = 9
_USED_KANJI_PATH = pathlib.Path(__file__).parent / ".cache" / "used_kanji.json"

# Fonts for Latin / kanji text
_FONT_PATHS = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Hiragino Sans.ttc",
    "/System/Library/Fonts/Hiragino Mincho ProN W3.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/ヒラギノ明朝 ProN W3.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]
_GLOB_FONT_PATTERNS = [
    "/System/Library/Fonts/Hirag*.ttc",
    "/System/Library/Fonts/*ラギノ*.ttc",
    "/System/Library/Fonts/Supplemental/*.ttf",
    "/Library/Fonts/*.ttf",
]

# Arabic-capable fonts only (Hiragino doesn't cover Arabic script)
_ARABIC_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/DecoTypeNastaleeqUrdu.ttc",
]


class State(Enum):
    WAITING = auto()
    FETCHING = auto()
    ANIMATING = auto()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in _FONT_PATHS:
        if pathlib.Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    for pattern in _GLOB_FONT_PATTERNS:
        for fp in sorted(glob.glob(pattern)):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_arabic_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in _ARABIC_FONT_PATHS:
        if pathlib.Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return _load_font(size)


def _overlay_text(img: Image.Image, name: dict[str, str], index: int, reading: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    margin = max(20, w // 60)

    arabic_font  = _load_arabic_font(max(16, w // 72))
    latin_font   = _load_font(max(12, w // 96))
    counter_font = _load_font(max(14, w // 84))

    pad = max(4, w // 200)
    y = margin
    for text, font, color in [
        (_shape_arabic(name["arabic"]), arabic_font,  (30, 30, 30)),
        (name["transliteration"],       latin_font,   (80, 80, 80)),
        (reading,                       latin_font,   (120, 120, 120)),
    ]:
        if not text:
            continue
        bb = draw.textbbox((0, 0), text, font=font)
        x = w - margin - (bb[2] - bb[0]) - bb[0]
        draw.text((x, y - bb[1]), text, font=font, fill=color)
        y += (bb[3] - bb[1]) + pad

    counter_text = f"{index + 1} / {_TOTAL}"
    bb = draw.textbbox((0, 0), counter_text, font=counter_font)
    cx = margin - bb[0]
    cy = h - margin - (bb[3] - bb[1]) - bb[1]
    draw.text((cx, cy), counter_text, font=counter_font, fill=(30, 30, 30))

    return out


def _loading_frame(name: dict[str, str], index: int, tick: int) -> Image.Image:
    img = Image.new("RGB", (A4_W, A4_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    dots = "." * ((tick // 10) % 4)
    font = _load_font(max(24, A4_W // 60))
    text = dots or " "
    bb = draw.textbbox((0, 0), text, font=font)
    tx = (A4_W - (bb[2] - bb[0])) // 2 - bb[0]
    ty = (A4_H - (bb[3] - bb[1])) // 2 - bb[1]
    draw.text((tx, ty), text, font=font, fill=(180, 180, 180))
    return _overlay_text(img, name, index, "")


def _build_result(
    client: anthropic.Anthropic,
    idx: int,
    used_kanji: set[str],
    used_lock: threading.Lock,
) -> tuple[str, str, list]:
    """Call Claude for kanji (unique across session), then fetch KanjiVG strokes in parallel."""
    name = _NAMES[idx]
    with used_lock:
        current_used = frozenset(used_kanji)
    kanji, reading = get_kanji(client, name, current_used)
    with used_lock:
        used_kanji.add(kanji)
        try:
            _USED_KANJI_PATH.parent.mkdir(parents=True, exist_ok=True)
            _USED_KANJI_PATH.write_text(
                json.dumps(sorted(used_kanji), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            print(f"[warn] Could not save {_USED_KANJI_PATH.name}: {e}")
    print(f"[fetch] {name['transliteration']} → {kanji} ({reading})")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        strokes = list(ex.map(fetch_char_strokes, kanji))
    return kanji, reading, strokes


class Installation:
    def __init__(self) -> None:
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.display = DisplayManager()
        self.state = State.WAITING
        self.index = 0

        # Active fetch — used only on cache miss
        self._result_queue: queue.Queue = queue.Queue(maxsize=1)
        self._abort = threading.Event()
        self._fetch_tick = 0

        # Prefetch cache: index → (kanji, reading, strokes)
        self._cache: dict[int, tuple[str, str, list]] = {}
        self._fetching: set[int] = set()
        self._cache_lock = threading.Lock()

        # Uniqueness tracking — persisted to disk so restarts don't repeat combos
        self._used_kanji: set[str] = set()
        try:
            if _USED_KANJI_PATH.exists():
                self._used_kanji = set(
                    json.loads(_USED_KANJI_PATH.read_text(encoding="utf-8"))
                )
                print(f"[99odd] Loaded {len(self._used_kanji)} used combos from disk")
        except Exception as e:
            print(f"[warn] Could not load {_USED_KANJI_PATH.name}: {e}")
        self._used_lock = threading.Lock()

        self._animator: KanjiAnimator | None = None
        self._current_reading = ""

    def _prefetch_next(self, from_index: int) -> None:
        for i in range(1, _PREFETCH_AHEAD + 1):
            idx = (from_index + i) % _TOTAL
            with self._cache_lock:
                if idx in self._cache or idx in self._fetching:
                    continue
                self._fetching.add(idx)

            def _worker(idx: int = idx) -> None:
                try:
                    result = _build_result(self.client, idx, self._used_kanji, self._used_lock)
                    with self._cache_lock:
                        self._cache[idx] = result
                    print(f"[prefetch] ready {idx + 1}/{_TOTAL}")
                except Exception as e:
                    print(f"[prefetch] failed idx {idx}: {e}")
                finally:
                    with self._cache_lock:
                        self._fetching.discard(idx)

            threading.Thread(target=_worker, daemon=True).start()

    def _navigate(self, delta: int) -> None:
        if self.state == State.WAITING:
            self.index = (_TOTAL - 1) if delta < 0 else 0
        else:
            self.index = (self.index + delta) % _TOTAL
        self._prefetch_next(self.index)

        with self._cache_lock:
            cached = self._cache.get(self.index)

        if cached is not None:
            kanji, reading, strokes = cached
            self._abort.set()
            try:
                self._result_queue.get_nowait()
            except queue.Empty:
                pass
            self._current_reading = reading
            self._animator = KanjiAnimator(kanji, strokes, (A4_W, A4_H))
            self._fetch_tick = 0
            self.state = State.ANIMATING
        else:
            self._start_fetch()

    def _start_fetch(self) -> None:
        self._abort.set()
        try:
            self._result_queue.get_nowait()
        except queue.Empty:
            pass
        self._abort = threading.Event()
        self._animator = None
        self._current_reading = ""
        self._fetch_tick = 0
        self.state = State.FETCHING

        idx = self.index
        abort = self._abort
        q = self._result_queue

        def _worker() -> None:
            try:
                result = _build_result(self.client, idx, self._used_kanji, self._used_lock)
                if not abort.is_set():
                    with self._cache_lock:
                        self._cache[idx] = result
                    q.put(result)
            except Exception as e:
                if not abort.is_set():
                    q.put(e)

        threading.Thread(target=_worker, daemon=True).start()

    def _bind_keys(self) -> None:
        self.display.root.bind("<Left>",  lambda _e: self._navigate(-1))
        self.display.root.bind("<Right>", lambda _e: self._navigate(+1))
        self.display.root.focus_force()

    def _tick(self, ritual: ClapRitual) -> None:
        if ritual.double.is_set():
            ritual.double.clear()
            self._navigate(+1)
            return

        if self.state == State.FETCHING:
            self._fetch_tick += 1
            frame = _loading_frame(_NAMES[self.index], self.index, self._fetch_tick)
            self.display.show_image(frame)
            try:
                result = self._result_queue.get_nowait()
                if isinstance(result, Exception):
                    print(f"[error] Fetch failed: {result}")
                    return
                kanji, reading, strokes = result
                self._current_reading = reading
                self._animator = KanjiAnimator(kanji, strokes, (A4_W, A4_H))
                self.state = State.ANIMATING
            except queue.Empty:
                pass

        elif self.state == State.ANIMATING and self._animator is not None:
            frame = self._animator.tick()
            labeled = _overlay_text(frame, _NAMES[self.index], self.index, self._current_reading)
            self.display.show_image(labeled)

    def run(self) -> None:
        self._bind_keys()
        with ClapRitual() as ritual:
            self.display.show_waiting()
            self.display.start(lambda: self._tick(ritual))


def main() -> None:
    load_dotenv("venv/venv")
    if "ANTHROPIC_API_KEY" not in os.environ:
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set.\n"
            "Create a .env file with: ANTHROPIC_API_KEY=sk-ant-..."
        )

    print("[99odd] Available audio input devices:")
    print(sd.query_devices())
    print(f"\n[99odd] Clap mic device index: {CLAP_INPUT!r}")
    print("[99odd] Ready — double clap or arrow keys to begin\n")

    installation = Installation()
    try:
        installation.run()
    finally:
        installation.display.quit()


if __name__ == "__main__":
    main()
