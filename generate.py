from __future__ import annotations

import json
import anthropic

_SYSTEM = (
    "You are a Japanese calligrapher and Islamic scholar. "
    "Given a divine name of Allah, you choose 1–4 Japanese kanji characters (not Chinese simplified) "
    "that capture its spiritual essence as a visual mark — not a literal translation. "
    "Prefer common kanji (JLPT N5–N1) that have clear KanjiVG stroke data. "
    "Respond ONLY with valid JSON — no markdown, no commentary."
)

_USER = (
    'The divine name "{transliteration}" ({meaning}) is being revealed.\n'
    "Choose 1–4 Japanese kanji that should translate closely to its original meaning. If there are no direct translations, choose kanji(s) that feel like its visual essence or spiritual signature.\n"
    'Return exactly: {{"kanji": "<1-4 chars>", "reading": "<romaji reading, should read like it is a single name, only lowercase letters, only alphabetic characters, no japanese or arabic characters>"}}'
)

_AVOID_NOTE = (
    "\nThese exact combinations are already taken by other names — do NOT repeat them: {combos}."
)


def get_kanji(
    client: anthropic.Anthropic,
    name: dict[str, str],
    used: frozenset[str] = frozenset(),
) -> tuple[str, str]:
    """
    Ask Claude Haiku to pick 1–4 kanji for the given divine name.
    Returns (kanji_string, reading_string).
    The returned combination will not appear in `used` unless all 4 attempts fail.
    """
    avoid: frozenset[str] = frozenset(used)
    last_valid: tuple[str, str] | None = None

    for attempt in range(4):
        avoid_note = (
            _AVOID_NOTE.format(combos=", ".join(sorted(avoid)))
            if avoid else ""
        )
        prompt = _USER.format(
            transliteration=name["transliteration"],
            meaning=name["meaning"],
        ) + avoid_note

        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=128,
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            block = next(b for b in response.content if b.type == "text")
            text = block.text.strip()
            if text.startswith("```"):
                parts = text.split("```")
                text = parts[1].lstrip("json").strip() if len(parts) > 1 else text
            data = json.loads(text)
            kanji = str(data["kanji"]).strip()[:4]
            reading = str(data["reading"]).strip()
            last_valid = (kanji, reading)
            if kanji not in used:
                return kanji, reading
            avoid = avoid | {kanji}
            print(f"[gen] {kanji!r} already used, retrying ({attempt + 1}/4)...")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"[warn] JSON parse failed ({e}), retrying ({attempt + 1}/4)...")

    if last_valid is not None:
        print(f"[warn] No unique kanji after 4 tries; reusing {last_valid[0]!r}")
        return last_valid
    raise RuntimeError(
        f"Could not get valid kanji for {name['transliteration']} after 4 attempts"
    )
