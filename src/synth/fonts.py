"""Font discovery, style grouping, capability probing, variable-weight loading, and glyph-safe text adaptation."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOWNLOADED_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

EXCLUDED_FONT_FAMILIES: tuple[str, ...] = ("Rubik Pixels", "Pixelify Sans", "Rubik Broken Fax")

RU_UPPER_ALL = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
RU_LOWER_ALL = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
LATIN_UPPER_ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LATIN_LOWER_ALL = "abcdefghijklmnopqrstuvwxyz"
DIGITS_ALL = "0123456789"

SYSTEM_STYLE_PATTERNS: Dict[str, tuple[str, ...]] = {
    "sys_sans": ("arial", "segoeui", "calibri", "tahoma", "verdana", "trebuc", "bahnschrift"),
    "sys_serif": ("times", "georgia", "cambria", "constan", "palatino"),
    "sys_mono": ("consola", "cour", "cascadia", "lucon"),
    "sys_hand": ("comic", "segoepr", "segoesc", "impact"),
}

_UNICASE_CHECK_PAIRS: tuple[tuple[str, str], ...] = (
    ("А", "а"),
    ("Б", "б"),
    ("Е", "е"),
    ("Ж", "ж"),
    ("Р", "р"),
    ("A", "a"),
    ("E", "e"),
    ("R", "r"),
)
_SMALL_CAPS_SIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("A", "a"),
    ("E", "e"),
    ("R", "r"),
    ("Е", "е"),
)
_RU_DISTINCT_PAIRS: tuple[tuple[str, str], ...] = (
    ("З", "Э"),
    ("О", "П"),
    ("Г", "Д"),
    ("Ж", "Ф"),
    ("Ч", "Я"),
    ("з", "э"),
    ("о", "п"),
)


@dataclass(frozen=True)
class FontSpec:
    """Metadata and glyph capability flags for a single TTF/OTF font file."""

    path: Path
    style: str
    family: str
    has_ruble: bool = True
    has_numero: bool = True
    has_lowercase: bool = True
    is_variable: bool = False
    bold_path: Optional[Path] = None


@dataclass(frozen=True)
class FontCatalog:
    """All discovered fonts indexed by typographic style."""

    by_style: Dict[str, List[FontSpec]]

    @property
    def all_fonts(self) -> List[FontSpec]:
        seen: set[Path] = set()
        out: List[FontSpec] = []
        for specs in self.by_style.values():
            for spec in specs:
                if spec.path not in seen:
                    seen.add(spec.path)
                    out.append(spec)
        return out

    def fonts_for_styles(
        self,
        styles: Sequence[str],
        require_lowercase: bool = False,
        exclude_families: Sequence[str] | frozenset[str] = EXCLUDED_FONT_FAMILIES,
    ) -> List[FontSpec]:
        excluded = frozenset(exclude_families)
        result: List[FontSpec] = []
        for st in styles:
            for spec in self.by_style.get(st, []):
                if spec.family in excluded:
                    continue
                if require_lowercase and not spec.has_lowercase:
                    continue
                result.append(spec)
        if not result and excluded:
            # Retry without family exclusion before falling back across all styles.
            for st in styles:
                for spec in self.by_style.get(st, []):
                    if require_lowercase and not spec.has_lowercase:
                        continue
                    result.append(spec)
        if not result:
            result = [
                s
                for s in self.all_fonts
                if s.family not in excluded and (not require_lowercase or s.has_lowercase)
            ]
        if not result:
            result = [s for s in self.all_fonts if (not require_lowercase or s.has_lowercase)]
        return result


def _resized_mask_cosine_sim(font: ImageFont.FreeTypeFont, upper: str, lower: str) -> float:
    mu = font.getmask(upper)
    ml = font.getmask(lower)
    if mu.size[0] == 0 or mu.size[1] == 0 or ml.size[0] == 0 or ml.size[1] == 0:
        return 0.0
    bu, bl = bytes(mu), bytes(ml)
    if bu == bl:
        return 1.0
    iu = Image.frombytes("L", mu.size, bu)
    il = Image.frombytes("L", ml.size, bl).resize(mu.size, Image.Resampling.BILINEAR)
    va = np.asarray(iu, dtype=np.float32).ravel()
    vb = np.asarray(il, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-6 else 0.0


def _detect_has_lowercase(font: ImageFont.FreeTypeFont) -> bool:
    """Detect both unicase all-caps (Ruslan Display) and small-caps (Amatic SC) fonts."""
    exact_matches = sum(
        1 for up, lo in _UNICASE_CHECK_PAIRS if bytes(font.getmask(up)) == bytes(font.getmask(lo))
    )
    if exact_matches >= len(_UNICASE_CHECK_PAIRS) // 2:
        return False

    hx = sum(font.getmask(c).size[1] for c in ("a", "e", "а", "е")) / 4.0
    hasc = sum(font.getmask(c).size[1] for c in ("b", "d", "h", "б")) / 4.0
    asc_ratio = hasc / max(1.0, hx)
    mean_sim = sum(_resized_mask_cosine_sim(font, u, l) for u, l in _SMALL_CAPS_SIM_PAIRS) / len(
        _SMALL_CAPS_SIM_PAIRS
    )
    if asc_ratio < 1.12 and mean_sim >= 0.80:
        return False
    return True


def probe_font_capabilities(font_path: Path, size: int = 28) -> dict | None:
    """Verify full Cyrillic + Latin + digit glyph coverage and detect case, currency, and variable axes."""
    try:
        font = ImageFont.truetype(str(font_path), size=size)
        missing_mark = bytes(font.getmask("\uffff"))

        def _render_nonempty(ch: str) -> bytes | None:
            m = font.getmask(ch)
            if m.size[0] == 0 or m.size[1] == 0:
                return None
            raw = bytes(m)
            if raw == missing_mark:
                return None
            return raw

        ru_up_masks: Dict[str, bytes] = {}
        for ch in RU_UPPER_ALL:
            raw = _render_nonempty(ch)
            if raw is None:
                return None
            ru_up_masks[ch] = raw

        ru_lo_masks: Dict[str, bytes] = {}
        for ch in RU_LOWER_ALL:
            raw = _render_nonempty(ch)
            if raw is None:
                return None
            ru_lo_masks[ch] = raw

        if len(set(ru_up_masks.values())) < 32 or len(set(ru_lo_masks.values())) < 32:
            return None

        all_masks = {**ru_up_masks, **ru_lo_masks}
        for a, b in _RU_DISTINCT_PAIRS:
            if all_masks[a] == all_masks[b]:
                return None

        for group, min_unique in (
            (LATIN_UPPER_ALL, 25),
            (LATIN_LOWER_ALL, 25),
            (DIGITS_ALL, 10),
        ):
            grp_masks: set[bytes] = set()
            for ch in group:
                raw = _render_nonempty(ch)
                if raw is None:
                    return None
                grp_masks.add(raw)
            if len(grp_masks) < min_unique:
                return None

        def has_char(ch: str) -> bool:
            try:
                m = font.getmask(ch)
                return m.size[0] > 0 and m.size[1] > 0 and bytes(m) != missing_mark
            except Exception:
                return False

        is_variable = False
        try:
            is_variable = bool(font.get_variation_axes())
        except Exception:
            is_variable = False

        return {
            "has_ruble": has_char("₽"),
            "has_numero": has_char("№"),
            "has_lowercase": _detect_has_lowercase(font),
            "is_variable": is_variable,
        }
    except Exception:
        return None


def _probe_system_font(font_path: Path) -> FontSpec | None:
    caps = probe_font_capabilities(font_path, size=24)
    if caps is None:
        return None
    return FontSpec(
        path=font_path,
        style="system",
        family=font_path.stem,
        has_ruble=bool(caps["has_ruble"]),
        has_numero=bool(caps["has_numero"]),
        has_lowercase=bool(caps["has_lowercase"]),
        is_variable=bool(caps["is_variable"]),
    )


def _classify_system_font(filename_lower: str) -> str:
    for style, patterns in SYSTEM_STYLE_PATTERNS.items():
        if any(p in filename_lower for p in patterns):
            return style
    return "other"


def load_pil_font(
    spec: FontSpec,
    size: int,
    rng: random.Random | None = None,
    prefer_bold: bool = False,
) -> ImageFont.FreeTypeFont:
    """Load a FreeType font, choosing Bold companion or variable Weight >= 400 when applicable."""
    chosen_path = spec.path
    if prefer_bold and spec.bold_path is not None and spec.bold_path.exists():
        chosen_path = spec.bold_path

    pil_font = ImageFont.truetype(str(chosen_path), size=size)
    if spec.is_variable or prefer_bold:
        try:
            axes = pil_font.get_variation_axes()
        except Exception:
            axes = []
        if axes:
            weight_idx = next(
                (i for i, a in enumerate(axes) if a.get("name", b"").lower() in (b"weight", b"wght")),
                None,
            )
            if weight_idx is not None:
                w_axis = axes[weight_idx]
                w_min = float(w_axis.get("minimum", 400))
                w_max = float(w_axis.get("maximum", 700))
                if prefer_bold:
                    target_w = float(rng.choice((600, 700)) if rng is not None else 700)
                else:
                    target_w = float(rng.choice((400, 450, 500, 600)) if rng is not None else 450)
                clamped_w = min(w_max, max(400.0, w_min, target_w))
                vals = [
                    clamped_w if idx == weight_idx else float(a.get("default", 0))
                    for idx, a in enumerate(axes)
                ]
                try:
                    pil_font.set_variation_by_axes(vals)
                except Exception:
                    pass
    return pil_font


def adapt_text_to_font(text: str, spec: FontSpec, pil_font: ImageFont.ImageFont) -> str:
    """Keep rendered pixels and ground-truth string 100% aligned when glyphs are missing or anomalous."""
    out = text
    if not spec.has_ruble:
        out = out.replace("₽", "руб.")
    if not spec.has_numero:
        out = out.replace("№", "#")

    # Guard rare typographic symbols ('₽', '№', '€', '—', '×', '°', '•', '→', '…', '«/»', '@', '`')
    # BEFORE uppercasing so display fonts without lowercase never leak lowercase fallback words.
    try:
        missing_mark = bytes(pil_font.getmask("\uffff"))
        size_px = float(getattr(pil_font, "size", 24) or 24)
        replacements = {
            "₽": "руб.",
            "№": "#",
            "€": "EUR",
            "—": "-",
            "–": "-",
            "×": "x",
            "°": " град.",
            "•": "-",
            "→": "->",
            "…": "...",
            "«": '"',
            "»": '"',
            "@": "(at)",
            "`": "'",
        }
        for sym, alt in replacements.items():
            if sym not in out:
                continue
            m = pil_font.getmask(sym)
            is_missing = m.size[0] == 0 or m.size[1] == 0 or bytes(m) == missing_mark
            if not is_missing and sym == "`":
                adv = float(pil_font.getlength(sym)) if hasattr(pil_font, "getlength") else float(m.size[0])
                ink_max = max(bytes(m)) if bytes(m) else 0
                if ink_max == 0 or adv > 2.2 * size_px:
                    is_missing = True
            if is_missing:
                out = out.replace(sym, alt)
    except Exception:
        pass

    if not spec.has_lowercase:
        out = out.upper()
    return out


def discover_fonts(
    fonts_dir: Path = DOWNLOADED_FONTS_DIR,
    include_system_fonts: bool = False,
) -> FontCatalog:
    """Load downloaded Google Fonts catalog and optionally probe a capped clean subset of OS fonts."""
    by_style: Dict[str, List[FontSpec]] = {}

    manifest_path = fonts_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("fonts", []):
            fpath = fonts_dir / item["file"]
            if not fpath.exists():
                continue
            bold_rel = item.get("bold_file")
            bpath = (fonts_dir / bold_rel) if bold_rel else None
            if bpath is not None and not bpath.exists():
                bpath = None
            style = item["style"]
            by_style.setdefault(style, []).append(
                FontSpec(
                    path=fpath,
                    style=style,
                    family=item["family"],
                    has_ruble=bool(item.get("has_ruble", True)),
                    has_numero=bool(item.get("has_numero", True)),
                    has_lowercase=bool(item.get("has_lowercase", True)),
                    is_variable=bool(item.get("is_variable", False)),
                    bold_path=bpath,
                )
            )

    # Skip scanning OS system font directories when downloaded fonts are available unless requested.
    if not include_system_fonts and by_style:
        return FontCatalog(by_style=by_style)

    search_dirs: List[Path] = []
    windir = os.environ.get("WINDIR")
    if windir:
        search_dirs.append(Path(windir) / "Fonts")
    search_dirs.extend([Path("C:/Windows/Fonts"), Path("/usr/share/fonts")])

    seen_dirs: set[Path] = set()
    probed_sys = 0
    max_sys_fonts = 12
    for base in search_dirs:
        if not base.exists() or base in seen_dirs or probed_sys >= max_sys_fonts:
            continue
        seen_dirs.add(base)
        for path in sorted(base.glob("*.ttf")):
            if probed_sys >= max_sys_fonts:
                break
            style = _classify_system_font(path.name.lower())
            if style == "other":
                continue
            spec = _probe_system_font(path)
            if spec is not None:
                probed_sys += 1
                by_style.setdefault(style, []).append(
                    FontSpec(
                        path=spec.path,
                        style=style,
                        family=spec.family,
                        has_ruble=spec.has_ruble,
                        has_numero=spec.has_numero,
                        has_lowercase=spec.has_lowercase,
                        is_variable=spec.is_variable,
                    )
                )

    return FontCatalog(by_style=by_style)
