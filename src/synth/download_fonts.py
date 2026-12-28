"""Download and verify ~100 open-license Cyrillic fonts (20 styles x 5 families) from Google Fonts."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

from src.synth.fonts import EXCLUDED_FONT_FAMILIES, probe_font_capabilities


STYLE_FONTS: Dict[str, List[str]] = {
    "01_ui_grotesk": ["Inter", "Roboto", "Open Sans", "Golos Text", "Onest"],
    "02_geometric_sans": ["Montserrat", "Manrope", "Jost", "Raleway", "Rubik"],
    "03_humanist_sans": ["PT Sans", "Fira Sans", "IBM Plex Sans", "Ubuntu", "Nunito"],
    "04_condensed_sans": ["Roboto Condensed", "PT Sans Narrow", "Fira Sans Condensed", "Oswald", "Ubuntu Condensed"],
    "05_extra_condensed": ["Alumni Sans", "Yanone Kaffeesatz", "Fira Sans Extra Condensed", "Sofia Sans Extra Condensed", "Cuprum"],
    "06_rounded_soft": ["Comfortaa", "Nunito Sans", "M PLUS Rounded 1c", "Zen Maru Gothic", "Balsamiq Sans"],
    "07_classic_book_serif": ["PT Serif", "Noto Serif", "Lora", "Merriweather", "EB Garamond"],
    "08_editorial_serif": ["Playfair Display", "Literata", "Source Serif 4", "Spectral", "Cormorant Garamond"],
    "09_modern_serif_display": ["Alice", "Prata", "Oranienbaum", "Yeseva One", "Forum"],
    "10_slab_serif": ["Roboto Slab", "Bitter", "Podkova", "Kelly Slab", "Ledger"],
    "11_code_mono": ["JetBrains Mono", "Fira Code", "IBM Plex Mono", "Source Code Pro", "Victor Mono"],
    "12_terminal_receipt_mono": ["PT Mono", "Roboto Mono", "Ubuntu Mono", "Anonymous Pro", "Martian Mono"],
    "13_handwriting_casual": ["Caveat", "Bad Script", "Neucha", "Pangolin", "Playpen Sans"],
    "14_handwriting_calligraphic": ["Marck Script", "Pacifico", "Comforter Brush", "Great Vibes", "Lobster"],
    "15_marker_sketch": ["Amatic SC", "Shantell Sans", "LXGW Marker Gothic", "Hachi Maru Pop", "Yomogi"],
    "16_pixel_retro_game": ["Press Start 2P", "Rubik Mono One", "DotGothic16", "Handjet", "Tiny5"],
    "17_scifi_tech_game": ["Exo 2", "Jura", "Play", "Tektur", "Russo One"],
    "18_heavy_poster": ["Dela Gothic One", "Seymour One", "Unbounded", "Days One", "Prosto One"],
    "19_aged_distressed": ["Rubik Distressed", "Rubik Dirt", "Rubik Broken Fax", "Rubik Wet Paint", "Underdog"],
    "20_historic_slavic_art": ["Philosopher", "Poiret One", "Ruslan Display", "Orelega One", "El Messiri"],
}

_WIDTH_DEPRIORITIZE_TOKENS: Tuple[str, ...] = (
    "extracondensed",
    "semicondensed",
    "condensed",
    "narrow",
    "extraexpanded",
    "expanded",
)


def _norm_font_stem(filename: str) -> str:
    return re.sub(r"[-_\s]+", "", Path(filename).stem.lower())


def _has_width_variant(filename: str) -> bool:
    norm = _norm_font_stem(filename)
    return any(tok in norm for tok in _WIDTH_DEPRIORITIZE_TOKENS)


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "OmniOrient-OCR/1.0"})
    raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    if raw.startswith(")]}'"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[4:]
    return json.loads(raw)


def _pick_primary_ttf(file_refs: List[dict]) -> dict:
    ttfs = [f for f in file_refs if f["filename"].lower().endswith((".ttf", ".otf"))]
    if not ttfs:
        raise RuntimeError("No TTF/OTF file found in Google Fonts manifest")

    def _sort_key(ref: dict) -> tuple:
        stem = Path(ref["filename"]).stem.lower()
        norm = _norm_font_stem(ref["filename"])
        is_italic = 1 if "italic" in norm else 0
        width_penalty = 1 if _has_width_variant(ref["filename"]) else 0
        # Prefer static Regular, then Variable[wght], then any other static upright file.
        if "regular" in norm and "[" not in stem:
            style_rank = 0
        elif "[" in stem:
            style_rank = 1
        else:
            style_rank = 2
        m_pt = re.search(r"(\d+)pt", stem)
        pt_penalty = 0 if not m_pt else (1 if int(m_pt.group(1)) in (18, 24) else 2)
        return (is_italic, width_penalty, style_rank, pt_penalty, len(stem), stem)

    return min(ttfs, key=_sort_key)


def _pick_bold_ttf(file_refs: List[dict], primary_ref: dict | None = None) -> dict | None:
    """Optionally select a non-italic Bold or SemiBold static companion matching width & optical size."""
    ttfs = [f for f in file_refs if f["filename"].lower().endswith((".ttf", ".otf"))]
    if not ttfs:
        return None
    if primary_ref is not None:
        p_stem = Path(primary_ref["filename"]).stem.lower()
        if "[" in p_stem:
            # Variable fonts adjust Weight axis natively via set_variation_by_axes.
            return None
        p_has_width = _has_width_variant(primary_ref["filename"])
        p_pt = re.search(r"(\d+)pt", p_stem)
        p_pt_str = p_pt.group(0) if p_pt else None
    else:
        p_has_width = False
        p_pt_str = None

    candidates: List[tuple[int, int, str, dict]] = []
    for ref in ttfs:
        stem = Path(ref["filename"]).stem.lower()
        norm = _norm_font_stem(ref["filename"])
        if "italic" in norm or "[" in stem:
            continue
        if primary_ref is not None and _has_width_variant(ref["filename"]) != p_has_width:
            continue
        c_pt = re.search(r"(\d+)pt", stem)
        if p_pt_str and (not c_pt or c_pt.group(0) != p_pt_str):
            continue
        if re.search(r"[-_]bold$", stem):
            candidates.append((0, len(stem), stem, ref))
        elif re.search(r"[-_]semibold$", stem):
            candidates.append((1, len(stem), stem, ref))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1], item[2]))[3]


def inspect_font_capabilities(font_path: Path) -> dict | None:
    """Verify full Cyrillic + Latin + digit rendering and inspect optional glyphs/case/variable axes."""
    return probe_font_capabilities(font_path, size=28)


def _ensure_ttf(ref: dict, dest: Path) -> None:
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(ref["url"], headers={"User-Agent": "OmniOrient-OCR/1.0"})
        dest.write_bytes(urllib.request.urlopen(req, timeout=45).read())


def download_one(task: Tuple[str, str, Path]) -> dict:
    style, family, out_dir = task
    style_dir = out_dir / style
    style_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://fonts.google.com/download/list?family={urllib.parse.quote(family)}"
    data = _fetch_json(url)
    file_refs = data["manifest"]["fileRefs"]
    ref = _pick_primary_ttf(file_refs)
    filename = Path(ref["filename"]).name
    dest = style_dir / filename
    _ensure_ttf(ref, dest)

    caps = inspect_font_capabilities(dest)
    if caps is None:
        raise RuntimeError(f"Glyph verification failed for {family} ({dest.name})")

    entry = {
        "style": style,
        "family": family,
        "file": str(dest.relative_to(out_dir)).replace("\\", "/"),
        "size_kb": round(dest.stat().st_size / 1024, 1),
        **caps,
    }

    bold_ref = _pick_bold_ttf(file_refs, primary_ref=ref)
    if bold_ref is not None:
        bold_name = Path(bold_ref["filename"]).name
        if bold_name != filename:
            bold_dest = style_dir / bold_name
            try:
                _ensure_ttf(bold_ref, bold_dest)
                if inspect_font_capabilities(bold_dest) is not None:
                    entry["bold_file"] = str(bold_dest.relative_to(out_dir)).replace("\\", "/")
                else:
                    bold_dest.unlink(missing_ok=True)
            except Exception:
                bold_dest.unlink(missing_ok=True)

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 100 Cyrillic Google Fonts (20 styles x 5).")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/fonts"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(style, family, args.out_dir) for style, families in STYLE_FONTS.items() for family in families]

    results: List[dict] = []
    failures: List[Tuple[str, str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_map = {pool.submit(download_one, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(fut_map):
            style, family, _ = fut_map[fut]
            try:
                res = fut.result()
                results.append(res)
            except Exception as exc:
                failures.append((style, family, str(exc)))

    results.sort(key=lambda r: (r["style"], r["family"]))
    manifest = {
        "total_downloaded": len(results),
        "failed": failures,
        "styles_count": len(STYLE_FONTS),
        "fonts": results,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Downloaded & verified: {len(results)}/{len(tasks)} fonts across {len(STYLE_FONTS)} styles.")
    if failures:
        print("Failures:", failures)


if __name__ == "__main__":
    main()
