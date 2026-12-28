"""3D-perspective scene renderers across 9 source types, contrasting random colors, and exact line-quad tracking."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.synth.colors import (
    ColorChoice,
    RGB,
    pick_contrasting_color,
    pick_contrasting_palette,
    pick_muted_ui_color,
    random_saturated_rgb,
    wcag_contrast_ratio,
)
from src.synth.corpus import (
    DocumentContent,
    format_markdown_table,
    generate_game_3d_texts,
    generate_game_hud_doc,
    generate_ide_chrome_items,
    generate_invoice_doc,
    generate_label_doc,
    generate_messenger_doc,
    generate_paragraph_doc,
    generate_receipt_doc,
    generate_stamp_text,
    generate_table_doc,
    generate_terminal_doc,
    generate_ui_sidebar_items,
    generate_web_ui_doc,
    is_pure_separator,
)
from src.synth.degradations import (
    NoiseSpec,
    PROFILES,
    Point2D,
    apply_noise_spec,
    find_perspective_coeffs,
    make_desk_surface,
    make_paper_background,
    mod_backside_bleedthrough,
    mod_crt_scanlines,
    mod_crumple_folds,
    mod_ink_fade_streaks,
    mod_moire_screen_grid,
    project_3d_plane_with_points,
    sample_noise_spec,
)
from src.synth.fonts import EXCLUDED_FONT_FAMILIES, FontCatalog, FontSpec, adapt_text_to_font, load_pil_font


Quad = Tuple[Point2D, Point2D, Point2D, Point2D]

ORIENTATION_BUCKETS = (
    "upright_0",
    "upside_down_180",
    "sideways_90_270",
    "arbitrary_angle",
    "mixed_orientation",
)

SOURCE_TYPES = (
    "clean_scan_doc",
    "phone_photo_paper",
    "phone_photo_screen",
    "game_screenshot",
    "game_3d_shapes",
    "web_ui_screenshot",
    "terminal_ide_screenshot",
    "receipt_thermal_label",
    "messenger_social_card",
)

SOURCE_WEIGHTS: Dict[str, float] = {
    "clean_scan_doc": 0.14,
    "phone_photo_paper": 0.20,
    "phone_photo_screen": 0.13,
    "game_screenshot": 0.12,
    "game_3d_shapes": 0.12,
    "web_ui_screenshot": 0.10,
    "terminal_ide_screenshot": 0.06,
    "receipt_thermal_label": 0.08,
    "messenger_social_card": 0.05,
}

SOURCE_WEIGHTS_V2_UI_CLEAN: Dict[str, float] = {
    "web_ui_screenshot": 0.26,
    "terminal_ide_screenshot": 0.16,
    "clean_scan_doc": 0.18,
    "messenger_social_card": 0.13,
    "phone_photo_screen": 0.08,
    "phone_photo_paper": 0.07,
    "game_screenshot": 0.04,
    "game_3d_shapes": 0.04,
    "receipt_thermal_label": 0.04,
}

SOURCE_WEIGHTS_UNIFORM: Dict[str, float] = {src: 1.0 / len(SOURCE_TYPES) for src in SOURCE_TYPES}

SOURCE_WEIGHTS_BY_PROFILE: Dict[str, Dict[str, float]] = {
    "balanced": SOURCE_WEIGHTS,
    "v2_ui_clean": SOURCE_WEIGHTS_V2_UI_CLEAN,
    "uniform": SOURCE_WEIGHTS_UNIFORM,
}

EXCLUDED_RENDER_FAMILIES: Tuple[str, ...] = EXCLUDED_FONT_FAMILIES

STYLES_BY_SOURCE: Dict[str, Tuple[str, ...]] = {
    "clean_scan_doc": (
        "07_classic_book_serif",
        "08_editorial_serif",
        "09_modern_serif_display",
        "10_slab_serif",
        "01_ui_grotesk",
        "03_humanist_sans",
        "04_condensed_sans",
        "20_historic_slavic_art",
    ),
    "phone_photo_paper": (
        "07_classic_book_serif",
        "03_humanist_sans",
        "04_condensed_sans",
        "10_slab_serif",
        "13_handwriting_casual",
        "14_handwriting_calligraphic",
        "15_marker_sketch",
        "19_aged_distressed",
    ),
    "phone_photo_screen": (
        "01_ui_grotesk",
        "02_geometric_sans",
        "03_humanist_sans",
        "08_editorial_serif",
        "11_code_mono",
    ),
    "game_screenshot": (
        "16_pixel_retro_game",
        "17_scifi_tech_game",
        "18_heavy_poster",
        "15_marker_sketch",
        "20_historic_slavic_art",
        "02_geometric_sans",
    ),
    "game_3d_shapes": (
        "16_pixel_retro_game",
        "17_scifi_tech_game",
        "18_heavy_poster",
        "15_marker_sketch",
        "02_geometric_sans",
        "05_extra_condensed",
        "06_rounded_soft",
        "11_code_mono",
        "13_handwriting_casual",
        "20_historic_slavic_art",
    ),
    "web_ui_screenshot": (
        "01_ui_grotesk",
        "02_geometric_sans",
        "03_humanist_sans",
        "06_rounded_soft",
        "08_editorial_serif",
    ),
    "terminal_ide_screenshot": (
        "11_code_mono",
        "12_terminal_receipt_mono",
    ),
    "receipt_thermal_label": (
        "12_terminal_receipt_mono",
        "04_condensed_sans",
        "05_extra_condensed",
    ),
    "messenger_social_card": (
        "01_ui_grotesk",
        "06_rounded_soft",
        "03_humanist_sans",
        "13_handwriting_casual",
    ),
}


@dataclass(frozen=True)
class TrackedLine:
    """Single text line (or <=max_rec_chars word chunk) polygon in image coordinates.

    `points` stays ordered clockwise in READING orientation:
    (reading_TL, reading_TR, reading_BR, reading_BL).
    `kind`: "both" (<=max_rec_chars, valid for det+rec), "det" (full line >max_rec_chars),
    or "rec" (word-aligned <=max_rec_chars sub-chunk of a long line).
    """

    text: str
    points: Quad
    kind: str = "both"


@dataclass(frozen=True)
class RenderedSample:
    """One rendered image with full-page ground truth, tracked lines, and provenance."""

    image: Image.Image
    task: str  # "text" or "table"
    prompt: str
    ground_truth: str
    orientation_bucket: str
    angle_deg: float
    source_type: str
    noise_intensity: str
    noise_modifiers: Tuple[str, ...]
    font_families: Tuple[str, ...]
    lines: Tuple[TrackedLine, ...] = ()


# ---------------------------------------------------------------------------
# Exact geometric quad helpers
# ---------------------------------------------------------------------------


def _rect_to_quad(x0: float, y0: float, x1: float, y1: float) -> Quad:
    return ((float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1)))


def _flatten_lines(lines: Sequence[TrackedLine]) -> List[Point2D]:
    pts: List[Point2D] = []
    for ln in lines:
        pts.extend(ln.points)
    return pts


def _unflatten_lines(lines: Sequence[TrackedLine], pts: Sequence[Point2D]) -> List[TrackedLine]:
    out: List[TrackedLine] = []
    for idx, ln in enumerate(lines):
        base = idx * 4
        q: Quad = (pts[base], pts[base + 1], pts[base + 2], pts[base + 3])
        out.append(TrackedLine(text=ln.text, points=q, kind=ln.kind))
    return out


def _translate_lines(lines: Sequence[TrackedLine], dx: float, dy: float) -> List[TrackedLine]:
    return [
        TrackedLine(
            text=ln.text,
            points=tuple((p[0] + dx, p[1] + dy) for p in ln.points),  # type: ignore[arg-type]
            kind=ln.kind,
        )
        for ln in lines
    ]


def _scale_lines(lines: Sequence[TrackedLine], sx: float, sy: float) -> List[TrackedLine]:
    return [
        TrackedLine(
            text=ln.text,
            points=tuple((p[0] * sx, p[1] * sy) for p in ln.points),  # type: ignore[arg-type]
            kind=ln.kind,
        )
        for ln in lines
    ]


def _rotate_img_and_lines(
    img: Image.Image,
    lines: Sequence[TrackedLine],
    angle_deg: float,
    fill_rgb: RGB | Tuple[int, int, int, int],
    border_mode: str = "constant",
) -> Tuple[Image.Image, List[TrackedLine]]:
    """Rotate `img` counter-clockwise by `angle_deg` (expand=True) and transform line quads identically."""
    norm = angle_deg % 360.0
    if norm < 0.2 or norm > 359.8:
        return img, list(lines)

    w, h = img.size
    if abs(norm - 90.0) < 0.05:
        rot_img = img.transpose(Image.Transpose.ROTATE_90)
        new_lines = [
            TrackedLine(
                text=ln.text,
                points=tuple((p[1], float(w) - p[0]) for p in ln.points),  # type: ignore[arg-type]
                kind=ln.kind,
            )
            for ln in lines
        ]
        return rot_img, new_lines
    if abs(norm - 180.0) < 0.05:
        rot_img = img.transpose(Image.Transpose.ROTATE_180)
        new_lines = [
            TrackedLine(
                text=ln.text,
                points=tuple((float(w) - p[0], float(h) - p[1]) for p in ln.points),  # type: ignore[arg-type]
                kind=ln.kind,
            )
            for ln in lines
        ]
        return rot_img, new_lines
    if abs(norm - 270.0) < 0.05:
        rot_img = img.transpose(Image.Transpose.ROTATE_270)
        new_lines = [
            TrackedLine(
                text=ln.text,
                points=tuple((float(h) - p[1], p[0]) for p in ln.points),  # type: ignore[arg-type]
                kind=ln.kind,
            )
            for ln in lines
        ]
        return rot_img, new_lines

    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    hw, hh = w * 0.5, h * 0.5

    def _rot_rel(px: float, py: float) -> Point2D:
        rx = px - hw
        ry = py - hh
        return (c * rx + s * ry, -s * rx + c * ry)

    rel_corners = [_rot_rel(0.0, 0.0), _rot_rel(float(w), 0.0), _rot_rel(float(w), float(h)), _rot_rel(0.0, float(h))]
    min_x = min(p[0] for p in rel_corners)
    max_x = max(p[0] for p in rel_corners)
    min_y = min(p[1] for p in rel_corners)
    max_y = max(p[1] for p in rel_corners)
    out_w = max(8, int(math.ceil(max_x - min_x)))
    out_h = max(8, int(math.ceil(max_y - min_y)))
    ohw, ohh = out_w * 0.5, out_h * 0.5

    # Inverse transform from output (dx, dy) to input (sx, sy) for Image.Transform.AFFINE
    c_off = hw - c * ohw + s * ohh
    f_off = hh - s * ohw - c * ohh
    coeffs = (c, -s, c_off, s, c, f_off)

    if border_mode == "reflect":
        import cv2

        m_inv = np.array([[c, -s, c_off], [s, c, f_off]], dtype=np.float32)
        rot_np = cv2.warpAffine(
            np.asarray(img),
            m_inv,
            (out_w, out_h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        rot_img = Image.fromarray(rot_np, mode=img.mode)
    else:
        rot_img = img.transform(
            (out_w, out_h),
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=fill_rgb,
        )
    new_lines = [
        TrackedLine(
            text=ln.text,
            points=tuple((_rot_rel(p[0], p[1])[0] + ohw, _rot_rel(p[0], p[1])[1] + ohh) for p in ln.points),  # type: ignore[arg-type]
            kind=ln.kind,
        )
        for ln in lines
    ]
    return rot_img, new_lines


def _filter_and_clamp_lines(lines: Sequence[TrackedLine], w: int, h: int) -> List[TrackedLine]:
    kept: List[TrackedLine] = []
    for ln in lines:
        txt = ln.text.strip()
        if not txt or is_pure_separator(txt):
            continue
        xs = [p[0] for p in ln.points]
        ys = [p[1] for p in ln.points]
        if max(xs) < 2 or min(xs) > w - 3 or max(ys) < 2 or min(ys) > h - 3:
            continue
        clamped: Quad = tuple(  # type: ignore[assignment]
            (max(0.0, min(float(w - 1), p[0])), max(0.0, min(float(h - 1), p[1])))
            for p in ln.points
        )
        top_w = math.hypot(clamped[1][0] - clamped[0][0], clamped[1][1] - clamped[0][1])
        left_h = math.hypot(clamped[3][0] - clamped[0][0], clamped[3][1] - clamped[0][1])
        if top_w >= 8.0 and left_h >= 5.0:
            kept.append(TrackedLine(text=txt, points=clamped, kind=ln.kind))
    return kept


def ordered_det_points(quad: Quad) -> List[List[int]]:
    """Convert a tracked Quad into clockwise integer points starting at topmost-leftmost corner."""
    pts = [[int(round(p[0])), int(round(p[1]))] for p in quad]
    # Rotate cyclic list so the vertex closest to top-left (min x+y) comes first;
    # points remain clockwise for DBNet.
    start = min(range(4), key=lambda i: (pts[i][1] + pts[i][0] * 0.5, pts[i][0]))
    return [pts[(start + k) % 4] for k in range(4)]


def _min_area_rect_points(pts: Sequence[Point2D]) -> List[Point2D]:
    """Compute minimum-area enclosing rectangle corners for a convex quad via edge calipers."""
    best_area = float("inf")
    best_rect: Optional[List[Point2D]] = None
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen < 1e-8:
            continue
        ux, uy = ex / elen, ey / elen
        vx, vy = -uy, ux
        us = [px * ux + py * uy for px, py in pts]
        vs = [px * vx + py * vy for px, py in pts]
        u0, u1 = min(us), max(us)
        v0, v1 = min(vs), max(vs)
        area = (u1 - u0) * (v1 - v0)
        if area < best_area:
            best_area = area
            best_rect = [
                (u0 * ux + v0 * vx, u0 * uy + v0 * vy),
                (u1 * ux + v0 * vx, u1 * uy + v0 * vy),
                (u1 * ux + v1 * vx, u1 * uy + v1 * vy),
                (u0 * ux + v1 * vx, u0 * uy + v1 * vy),
            ]
    return best_rect if best_rect is not None else list(pts)


def _order_mini_box_like_paddle(pts: Sequence[Point2D]) -> Tuple[List[Point2D], float, float]:
    """Order corners identically to DBPostProcess.get_mini_boxes + get_rotate_crop_image."""
    rect = _min_area_rect_points(pts)
    s = sorted(rect, key=lambda p: p[0])
    i1, i4 = (0, 1) if s[1][1] > s[0][1] else (1, 0)
    i2, i3 = (2, 3) if s[3][1] > s[2][1] else (3, 2)
    box = [s[i1], s[i2], s[i3], s[i4]]

    uw = max(
        math.hypot(box[1][0] - box[0][0], box[1][1] - box[0][1]),
        math.hypot(box[2][0] - box[3][0], box[2][1] - box[3][1]),
        1.0,
    )
    uh = max(
        math.hypot(box[3][0] - box[0][0], box[3][1] - box[0][1]),
        math.hypot(box[2][0] - box[1][0], box[2][1] - box[1][1]),
        1.0,
    )
    if (uh / uw) >= 1.5:
        # Matches PaddleOCR get_rotate_crop_image: np.rot90(dst_img, k=1) (90 deg CCW)
        box = [box[1], box[2], box[3], box[0]]
        uw, uh = uh, uw
    return box, uw, uh


def extract_line_crop(
    img: Image.Image,
    quad: Quad,
    *,
    pad_x: float = 3.0,
    pad_y: float = 2.0,
) -> Tuple[Image.Image, bool]:
    """Extract a recognizer crop matching DBNet's `get_mini_boxes` + `get_rotate_crop_image`.

    Preserves upside-down orientation (`is_upside_down=True`) whenever PaddleOCR's
    `get_mini_boxes` + `get_rotate_crop_image` delivers an inverted crop, so `rec`
    trains on the exact orientation distribution seen at inference.
    """
    tl, tr, br, bl = quad
    w_top = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    h_left = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    ux = (tr[0] - tl[0]) / max(w_top, 1.0)
    uy = (tr[1] - tl[1]) / max(w_top, 1.0)
    vx = (bl[0] - tl[0]) / max(h_left, 1.0)
    vy = (bl[1] - tl[1]) / max(h_left, 1.0)

    exp_quad: List[Point2D] = [
        (tl[0] - ux * pad_x - vx * pad_y, tl[1] - uy * pad_x - vy * pad_y),
        (tr[0] + ux * pad_x - vx * pad_y, tr[1] + uy * pad_x - vy * pad_y),
        (br[0] + ux * pad_x + vx * pad_y, br[1] + uy * pad_x + vy * pad_y),
        (bl[0] - ux * pad_x + vx * pad_y, bl[1] - uy * pad_x + vy * pad_y),
    ]

    box, uw, uh = _order_mini_box_like_paddle(exp_quad)

    # Determine whether the resulting crop is upside-down relative to true reading direction (tl -> tr).
    rdx, rdy = tr[0] - tl[0], tr[1] - tl[1]
    rlen = max(math.hypot(rdx, rdy), 1e-6)
    urx, ury = rdx / rlen, rdy / rlen

    cdx, cdy = box[1][0] - box[0][0], box[1][1] - box[0][1]
    clen = max(math.hypot(cdx, cdy), 1e-6)
    ucx, ucy = cdx / clen, cdy / clen

    ddx, ddy = box[3][0] - box[0][0], box[3][1] - box[0][1]
    dlen = max(math.hypot(ddx, ddy), 1e-6)
    udx, udy = ddx / dlen, ddy / dlen

    dot_r = urx * ucx + ury * ucy
    dot_d = urx * udx + ury * udy
    upside_down = (dot_r < 0.0) if abs(dot_r) >= abs(dot_d) else (dot_d < 0.0)

    cw = max(16, int(round(uw)))
    ch = max(12, int(round(uh)))
    dst = [(0.0, 0.0), (float(cw), 0.0), (float(cw), float(ch)), (0.0, float(ch))]
    try:
        coeffs = find_perspective_coeffs(box, dst)
    except ValueError:
        xs = [pt[0] for pt in exp_quad]
        ys = [pt[1] for pt in exp_quad]
        bx0 = max(0, int(math.floor(min(xs))))
        by0 = max(0, int(math.floor(min(ys))))
        bx1 = min(img.width, max(bx0 + 4, int(math.ceil(max(xs)))))
        by1 = min(img.height, max(by0 + 4, int(math.ceil(max(ys)))))
        return img.crop((bx0, by0, bx1, by1)), upside_down

    crop = img.transform(
        (cw, ch),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=_sample_corner_rgb(img),
    )
    return crop, upside_down


# ---------------------------------------------------------------------------
# Font, text, and contrasting color drawing helpers
# ---------------------------------------------------------------------------


def _pick_font_spec(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    require_lowercase: bool = False,
) -> FontSpec:
    return rng.choice(
        catalog.fonts_for_styles(
            styles,
            require_lowercase=require_lowercase,
            exclude_families=EXCLUDED_RENDER_FAMILIES,
        )
    )


def _load_pil_font(
    spec: FontSpec,
    size: int,
    rng: random.Random | None = None,
    prefer_bold: bool = False,
) -> ImageFont.FreeTypeFont:
    return load_pil_font(spec, size=size, rng=rng, prefer_bold=prefer_bold)


def _measure_line_step(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    size: int,
    min_mult: float = 1.42,
    pad: int = 8,
) -> int:
    """Compute collision-free vertical line spacing from actual ascent+descent and glyph bbox height."""
    metrics_h = 0
    try:
        asc, desc = font.getmetrics()
        metrics_h = int(asc + desc)
    except Exception:
        metrics_h = 0
    bb = draw.textbbox((0, 0), "ЖдуgЙЁ№₽[]()/|Дд", font=font)
    bbox_h = int(bb[3] - bb[1])
    return max(int(math.ceil(size * min_mult)), metrics_h + pad, bbox_h + pad + 4)


_TIGHT_TRAILING_PUNCT: Tuple[str, ...] = (",", ".", ":", ";", ")", "]", "?", "!", "%")


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    if not text:
        return 0
    bb = draw.textbbox((0, 0), text, font=font)
    return max(int(bb[2] - bb[0]), int(bb[2]))


def _break_long_token(
    draw: ImageDraw.ImageDraw,
    token: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    """Split an unbreakable path/URL/code token across /, \\, _, -, ., =, & or chars to fit `max_width`."""
    if _text_width(draw, token, font) <= max_width or len(token) <= 1:
        return [token]
    parts = re.findall(r"[^/\\_.\-=&]+[/\\_.\-=&]*|[/\\_.\-=&]+", token) or [token]
    chunks: List[str] = []
    cur = ""
    for part in parts:
        trial = cur + part
        if _text_width(draw, trial, font) <= max_width:
            cur = trial
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if _text_width(draw, part, font) <= max_width:
            cur = part
        else:
            sub = ""
            for ch in part:
                if sub and _text_width(draw, sub + ch, font) > max_width:
                    chunks.append(sub)
                    sub = ch
                else:
                    sub += ch
            cur = sub
    if cur:
        chunks.append(cur)
    return chunks or [token]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    raw_words = text.split(" ")
    words: List[str] = []
    for w in raw_words:
        if words and w in ("₽", "руб.", "%", "кг", "шт.", "м", "ед.", "В"):
            words[-1] = f"{words[-1]} {w}"
        else:
            words.append(w)

    lines: List[str] = []
    current = ""
    for word in words:
        if not word and not current:
            continue
        trial = f"{current} {word}".strip() if current else word
        if _text_width(draw, trial, font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
                current = ""
            if _text_width(draw, word, font) <= max_width:
                current = word
            else:
                broken = _break_long_token(draw, word, font, max_width)
                lines.extend(broken[:-1])
                current = broken[-1]
    if current:
        lines.append(current)
    return lines or [""]


def _adapt_doc(
    doc: DocumentContent,
    title_spec: FontSpec,
    title_font: ImageFont.ImageFont,
    body_spec: FontSpec,
    body_font: ImageFont.ImageFont,
) -> DocumentContent:
    if doc.table_rows is not None:
        adapted_rows = [
            [adapt_text_to_font(cell, body_spec, body_font) for cell in row]
            for row in doc.table_rows
        ]
        return DocumentContent(task=doc.task, title="", lines=[], table_rows=adapted_rows)

    adapted_title = adapt_text_to_font(doc.title, title_spec, title_font) if doc.title else ""
    adapted_lines = [adapt_text_to_font(ln, body_spec, body_font) for ln in doc.lines]
    return DocumentContent(task=doc.task, title=adapted_title, lines=adapted_lines)


def _sample_corner_rgb(img: Image.Image) -> RGB:
    w, h = img.size
    pts = [(0, 0), (max(0, w - 1), 0), (0, max(0, h - 1)), (max(0, w - 1), max(0, h - 1))]
    rgbs = [img.getpixel(p)[:3] for p in pts]
    return tuple(sum(c[i] for c in rgbs) // 4 for i in range(3))  # type: ignore[return-value]


def _sample_arbitrary_angle(rng: random.Random, min_abs_deg: float = 6.0) -> float:
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return round(sign * rng.uniform(min_abs_deg, 176.0), 1)


def _append_tracked_line_and_chunks(
    tracked: List[TrackedLine],
    clean_txt: str,
    full_box: Tuple[float, float, float, float],
    pos_x: float,
    char_x_fn,
    pad_x: int,
    pad_y: int,
    max_rec_chars: int,
    min_box_h: float = 0.0,
) -> None:
    """Append full-line TrackedLine plus word-aligned rec sub-chunks when longer than `max_rec_chars`."""
    y0_full = float(full_box[1] - pad_y)
    y1_full = float(full_box[3] + pad_y)
    if min_box_h > 0.0 and (y1_full - y0_full) < min_box_h:
        extra = 0.5 * (min_box_h - (y1_full - y0_full))
        y0_full -= extra
        y1_full += extra
    q = _rect_to_quad(
        full_box[0] - pad_x,
        y0_full,
        full_box[2] + pad_x,
        y1_full,
    )
    if len(clean_txt) <= max_rec_chars:
        tracked.append(TrackedLine(text=clean_txt, points=q, kind="both"))
        return

    tracked.append(TrackedLine(text=clean_txt, points=q, kind="det"))
    tokens = [(m.start(), m.end()) for m in re.finditer(r"\S+", clean_txt)]
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    chunks: List[Tuple[int, int]] = []
    for ts, te in tokens:
        if span_start is None:
            if te - ts <= max_rec_chars:
                span_start, span_end = ts, te
        elif te - span_start <= max_rec_chars:
            span_end = te
        else:
            assert span_end is not None
            chunks.append((span_start, span_end))
            if te - ts <= max_rec_chars:
                span_start, span_end = ts, te
            else:
                span_start, span_end = None, None
    if span_start is not None and span_end is not None:
        chunks.append((span_start, span_end))

    y0_chunk = y0_full
    y1_chunk = y1_full
    for cs, ce in chunks:
        chunk_txt = clean_txt[cs:ce].strip()
        if not chunk_txt or is_pure_separator(chunk_txt):
            continue
        cx0 = (float(full_box[0]) if cs == 0 else float(char_x_fn(cs))) - float(pad_x)
        cx1 = float(char_x_fn(ce)) + float(pad_x)
        if cx1 - cx0 >= 10.0:
            tracked.append(
                TrackedLine(text=chunk_txt, points=_rect_to_quad(cx0, y0_chunk, cx1, y1_chunk), kind="rec")
            )


def _draw_tracked_line(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    rng: random.Random,
    tracked: List[TrackedLine],
    *,
    preferred_rgb: Optional[RGB] = None,
    min_luma_diff: float = 55.0,
    min_rgb_dist: float = 72.0,
    min_cr: float = 4.5,
    pad_x: int = 4,
    pad_y: int = 2,
    rgba_alpha: int = 255,
    force_shadow: bool = False,
    allow_outline_fallback: bool = True,
    max_outline_width: Optional[int] = None,
    max_rec_chars: int = 64,
    sample_canvas: Optional[Image.Image] = None,
) -> None:
    """Draw a single text string in a WCAG-verified contrasting color and append its TrackedLine."""
    clean_txt = text.strip()
    if not clean_txt or is_pure_separator(clean_txt):
        return

    bg_src = sample_canvas if sample_canvas is not None else canvas
    probe_box = draw.textbbox(pos, clean_txt, font=font)
    sample_box = (probe_box[0] - pad_x, probe_box[1] - pad_y, probe_box[2] + pad_x, probe_box[3] + pad_y)
    pool = [preferred_rgb] if preferred_rgb is not None else None
    fb_cr = min_cr if min_cr < 4.0 else 3.2
    choice: ColorChoice = pick_contrasting_color(
        bg_src,
        sample_box,
        rng,
        min_luma_diff=min_luma_diff,
        min_rgb_dist=min_rgb_dist,
        min_cr=min_cr,
        fallback_cr=fb_cr,
        allow_outline_fallback=allow_outline_fallback,
        candidate_pool=pool,
    )
    # If preferred_rgb failed contrast against this spot, re-pick freely so text never disappears.
    if preferred_rgb is not None and (
        choice.min_luma_diff < min_luma_diff * 0.72
        or choice.min_rgb_dist < min_rgb_dist * 0.75
        or choice.min_cr < min(min_cr, 3.2)
    ):
        choice = pick_contrasting_color(
            bg_src,
            sample_box,
            rng,
            min_luma_diff=min_luma_diff,
            min_rgb_dist=min_rgb_dist,
            min_cr=min_cr,
            fallback_cr=fb_cr,
            allow_outline_fallback=allow_outline_fallback,
            candidate_pool=None,
        )

    is_rgba = canvas.mode == "RGBA"
    fill_col = (*choice.text_rgb, rgba_alpha) if is_rgba else choice.text_rgb
    sw = choice.outline_width
    font_sz = int(getattr(font, "size", 24) or 24)
    if max_outline_width is not None:
        sw = min(sw, max_outline_width)
    elif font_sz < 18:
        sw = min(sw, 1)
    sfill = None
    if sw > 0 and choice.outline_rgb is not None:
        sfill = (*choice.outline_rgb, rgba_alpha) if is_rgba else choice.outline_rgb

    if force_shadow:
        sh_col = (0, 0, 0, min(220, rgba_alpha)) if is_rgba else (8, 8, 12)
        draw.text((pos[0] + 2, pos[1] + 2), clean_txt, font=font, fill=sh_col)

    draw.text(
        pos,
        clean_txt,
        font=font,
        fill=fill_col,
        stroke_width=sw,
        stroke_fill=sfill,
    )

    final_box = draw.textbbox(pos, clean_txt, font=font, stroke_width=sw)
    _append_tracked_line_and_chunks(
        tracked=tracked,
        clean_txt=clean_txt,
        full_box=(float(final_box[0]), float(final_box[1]), float(final_box[2]), float(final_box[3])),
        pos_x=float(pos[0]),
        char_x_fn=lambda char_idx: float(pos[0]) + (draw.textlength(clean_txt[:char_idx], font=font) if char_idx > 0 else 0.0),
        pad_x=pad_x,
        pad_y=pad_y,
        max_rec_chars=max_rec_chars,
        min_box_h=max(14.0, 0.72 * float(font_sz)),
    )


UI_ICON_KINDS: Tuple[str, ...] = ("folder", "gear", "search", "bullet", "plus", "triangle", "toggle")


def _draw_ui_vector_icon(
    draw: ImageDraw.ImageDraw,
    kind: str,
    ix0: int,
    iy0: int,
    iw: int,
    ih: int,
    fg_rgb: RGB,
    bg_rgb: RGB,
    rng: random.Random,
) -> None:
    """Draw a crisp vector UI icon strictly inside [ix0, ix0+iw] x [iy0, iy0+ih]."""
    ix1 = ix0 + iw
    iy1 = iy0 + ih
    cx = (ix0 + ix1) // 2
    cy = (iy0 + iy1) // 2
    if kind == "folder":
        tab_w = max(4, iw // 2)
        draw.rectangle([(ix0, iy0 + 1), (ix0 + tab_w, iy0 + 3)], fill=fg_rgb)
        draw.rounded_rectangle([(ix0, iy0 + 2), (ix1, iy1)], radius=2, outline=fg_rgb, width=1)
    elif kind == "gear":
        r_out = max(3, min(iw, ih) // 2 - 1)
        for ang in range(0, 360, 45):
            rad = math.radians(ang)
            px = int(round(cx + math.cos(rad) * (r_out + 1)))
            py = int(round(cy + math.sin(rad) * (r_out + 1)))
            draw.line([(cx, cy), (px, py)], fill=fg_rgb, width=1)
        draw.ellipse([(cx - r_out + 1, cy - r_out + 1), (cx + r_out - 1, cy + r_out - 1)], fill=fg_rgb)
        r_in = max(1, r_out // 2)
        draw.ellipse([(cx - r_in, cy - r_in), (cx + r_in, cy + r_in)], fill=bg_rgb)
    elif kind == "search":
        d = max(5, min(iw, ih) - 3)
        draw.ellipse([(ix0, iy0), (ix0 + d, iy0 + d)], outline=fg_rgb, width=1)
        draw.line([(ix0 + d - 1, iy0 + d - 1), (ix1, iy1)], fill=fg_rgb, width=2)
    elif kind == "bullet":
        r = max(2, min(iw, ih) // 4)
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=fg_rgb)
    elif kind == "plus":
        draw.line([(ix0 + 1, cy), (ix1 - 1, cy)], fill=fg_rgb, width=1)
        draw.line([(cx, iy0 + 1), (cx, iy1 - 1)], fill=fg_rgb, width=1)
    elif kind == "triangle":
        if rng.random() < 0.5:
            poly = [(ix0 + 2, iy0 + 1), (ix1 - 1, cy), (ix0 + 2, iy1 - 1)]
        else:
            poly = [(ix0 + 1, iy0 + 2), (ix1 - 1, iy0 + 2), (cx, iy1 - 1)]
        draw.polygon(poly, fill=fg_rgb)
    else:  # toggle
        draw.rounded_rectangle([(ix0, iy0 + 1), (ix1, iy1 - 1)], radius=max(2, (ih - 2) // 2), fill=fg_rgb)
        kr = max(2, (ih - 4) // 2)
        kx = ix1 - kr - 2 if rng.random() < 0.5 else ix0 + kr + 2
        draw.ellipse([(kx - kr, cy - kr), (kx + kr, cy + kr)], fill=bg_rgb)


def _draw_ui_label_with_optional_icon(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    rng: random.Random,
    tracked: List[TrackedLine],
    *,
    bg_rgb: RGB,
    preferred_rgb: Optional[RGB],
    icon_kind: Optional[str] = None,
    icon_rgb: Optional[RGB] = None,
    min_luma_diff: float = 55.0,
    min_rgb_dist: float = 72.0,
    min_cr: float = 4.5,
    allow_outline_fallback: bool = True,
    max_rec_chars: int = 64,
) -> None:
    """Draw a UI label and optionally a small detached vector icon 4-8px to its left."""
    clean_txt = text.strip()
    if not clean_txt or is_pure_separator(clean_txt):
        return
    if icon_kind is not None:
        probe = draw.textbbox(pos, clean_txt, font=font)
        th = max(8, probe[3] - probe[1])
        ih = max(8, min(13, th))
        iw = (ih + 6) if icon_kind == "toggle" else ih
        gap = rng.randint(6, 10)
        ix0 = probe[0] - gap - iw
        iy0 = ((probe[1] + probe[3]) // 2) - (ih // 2)
        if ix0 >= 4:
            ic_col = icon_rgb if icon_rgb is not None else (preferred_rgb or (150, 158, 170))
            _draw_ui_vector_icon(draw, icon_kind, ix0, iy0, iw, ih, ic_col, bg_rgb, rng)

    _draw_tracked_line(
        canvas,
        draw,
        pos,
        clean_txt,
        font,
        rng,
        tracked,
        preferred_rgb=preferred_rgb,
        min_luma_diff=min_luma_diff,
        min_rgb_dist=min_rgb_dist,
        min_cr=min_cr,
        allow_outline_fallback=allow_outline_fallback,
        max_rec_chars=max_rec_chars,
    )


def _draw_ui_window_controls(
    draw: ImageDraw.ImageDraw,
    right_x: int,
    mid_y: int,
    col: RGB,
) -> None:
    """Draw standalone window chrome '- □ ×' vector controls strictly outside OCR GT."""
    # Close '×'
    cx = right_x - 10
    draw.line([(cx - 4, mid_y - 4), (cx + 4, mid_y + 4)], fill=col, width=1)
    draw.line([(cx - 4, mid_y + 4), (cx + 4, mid_y - 4)], fill=col, width=1)
    # Maximize '□'
    mx = cx - 22
    draw.rectangle([(mx - 4, mid_y - 4), (mx + 4, mid_y + 4)], outline=col, width=1)
    # Minimize '-'
    nx = mx - 22
    draw.line([(nx - 4, mid_y + 2), (nx + 4, mid_y + 2)], fill=col, width=1)


def _draw_ui_minimap_scrollbar(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    y1: int,
    track_col: RGB,
    thumb_col: RGB,
    dot_col: RGB,
    rng: random.Random,
) -> None:
    """Draw a thin vertical dotted minimap / scrollbar strip strictly outside OCR GT."""
    if y1 - y0 < 40:
        return
    draw.rounded_rectangle([(x0, y0), (x0 + 8, y1)], radius=3, fill=track_col)
    span = y1 - y0
    thumb_h = max(18, int(span * rng.uniform(0.24, 0.48)))
    thumb_y0 = y0 + rng.randint(2, max(2, span - thumb_h - 2))
    draw.rounded_rectangle([(x0 + 1, thumb_y0), (x0 + 7, thumb_y0 + thumb_h)], radius=3, fill=thumb_col)
    for dy in range(y0 + 6, y1 - 4, rng.randint(7, 11)):
        if thumb_y0 <= dy <= thumb_y0 + thumb_h:
            continue
        dot_w = rng.randint(3, 6)
        draw.rectangle([(x0 + 1, dy), (x0 + 1 + dot_w, dy + 2)], fill=dot_col)


def _draw_ui_action_icons(
    draw: ImageDraw.ImageDraw,
    x0: int,
    mid_y: int,
    col: RGB,
    bg_rgb: RGB,
) -> None:
    """Draw standalone copy, chevron '>', and 3-dot '...' UI icons strictly outside OCR GT."""
    # Copy icon (two overlapping squares)
    draw.rectangle([(x0 + 3, mid_y - 5), (x0 + 11, mid_y + 3)], outline=col, width=1)
    draw.rectangle([(x0, mid_y - 2), (x0 + 8, mid_y + 6)], fill=bg_rgb, outline=col, width=1)
    # Three dots '...'
    dx = x0 + 22
    for k in range(3):
        cx = dx + k * 5
        draw.ellipse([(cx - 1, mid_y - 1), (cx + 1, mid_y + 1)], fill=col)
    # Chevron '>'
    vx = dx + 22
    draw.line([(vx, mid_y - 4), (vx + 4, mid_y)], fill=col, width=1)
    draw.line([(vx + 4, mid_y), (vx, mid_y + 4)], fill=col, width=1)


def _draw_qr_distractor(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    size: int,
    ink_rgb: RGB,
    bg_rgb: RGB,
    rng: random.Random,
) -> None:
    """Draw a monochrome QR-code-like block distractor on receipts strictly outside OCR GT."""
    grid = 13
    cell = max(2, size // grid)
    real_size = cell * grid
    draw.rectangle([(x0, y0), (x0 + real_size, y0 + real_size)], fill=bg_rgb)
    finder_origins = ((0, 0), (grid - 4, 0), (0, grid - 4))
    for r in range(grid):
        for c in range(grid):
            in_finder = False
            fill_on = False
            for fc, fr in finder_origins:
                if fc <= c < fc + 4 and fr <= r < fr + 4:
                    in_finder = True
                    border = c in (fc, fc + 3) or r in (fr, fr + 3)
                    center = (c == fc + 1 or c == fc + 2) and (r == fr + 1 or r == fr + 2)
                    fill_on = border or center
                    break
            if not in_finder:
                fill_on = rng.random() < 0.48
            if fill_on:
                px0, py0 = x0 + c * cell, y0 + r * cell
                draw.rectangle([(px0, py0), (px0 + cell - 1, py0 + cell - 1)], fill=ink_rgb)


def _draw_receipt_separator(
    draw: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y: int,
    ink_rgb: RGB,
    rng: random.Random,
) -> None:
    """Draw a purely visual dashed/dotted receipt divider (never emitted into OCR GT)."""
    dash = rng.choice([4, 6])
    gap = rng.choice([3, 4])
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x1, x + dash), y)], fill=ink_rgb, width=1)
        x += dash + gap


def _split_inline_code_segments(line: str) -> List[Tuple[str, bool]]:
    """Split a line into (text, is_code) segments around balanced backtick spans."""
    if "`" not in line or line.count("`") % 2 == 1:
        return [(line.replace("`", ""), False)]
    parts = re.split(r"(`[^`]+`)", line)
    segs: List[Tuple[str, bool]] = []
    for p in parts:
        if not p:
            continue
        if p.startswith("`") and p.endswith("`") and len(p) >= 3:
            segs.append((p[1:-1], True))
        else:
            segs.append((p, False))
    return segs


def _wrap_inline_segments(
    draw: ImageDraw.ImageDraw,
    raw_line: str,
    body_spec: FontSpec,
    body_font: ImageFont.ImageFont,
    mono_spec: FontSpec,
    mono_font: ImageFont.ImageFont,
    max_width: int,
) -> List[List[Tuple[str, bool]]]:
    """Adapt and wrap prose + inline-code segments cleanly so exact pixels match GT."""
    if "`" not in raw_line or raw_line.count("`") % 2 == 1:
        adapted = adapt_text_to_font(raw_line, body_spec, body_font)
        return [[(wl, False)] for wl in _wrap_text(draw, adapted, body_font, max_width)]

    raw_segs = _split_inline_code_segments(raw_line)
    # Build atomic word/code units preserving exact spacing between adjacent segments.
    units: List[Tuple[str, bool]] = []
    for seg_txt, is_code in raw_segs:
        sp = mono_spec if is_code else body_spec
        fn = mono_font if is_code else body_font
        ad = adapt_text_to_font(seg_txt, sp, fn)
        if not ad:
            continue
        if is_code:
            units.append((ad, True))
        else:
            for tok in re.findall(r"\s+|\S+", ad):
                if tok.strip() and _text_width(draw, tok, body_font) > max_width:
                    for piece in _break_long_token(draw, tok, body_font, max_width):
                        units.append((piece, False))
                else:
                    units.append((tok, False))

    def _unit_w(txt: str, is_code: bool, next_unit: Optional[Tuple[str, bool]]) -> float:
        fn = mono_font if is_code else body_font
        w = float(draw.textlength(txt, font=fn))
        if not is_code:
            return w
        tight = next_unit is not None and not next_unit[1] and next_unit[0][:1] in _TIGHT_TRAILING_PUNCT
        return w + (3.0 if tight else 7.0)

    lines_out: List[List[Tuple[str, bool]]] = []
    cur: List[Tuple[str, bool]] = []
    cur_w = 0.0
    for uidx, (txt, is_code) in enumerate(units):
        if not cur and not is_code and not txt.strip():
            continue
        nxt = units[uidx + 1] if uidx + 1 < len(units) else None
        uw = _unit_w(txt, is_code, nxt)
        if cur and cur_w + uw > max_width and txt.strip():
            carried: List[Tuple[str, bool]] = []
            if not is_code and txt[0] in _TIGHT_TRAILING_PUNCT and cur[-1][1] and len(cur) >= 2:
                carried.append(cur.pop())
            if cur and not cur[-1][1] and not cur[-1][0].strip():
                cur.pop()
            if cur:
                lines_out.append(cur)
            cur = [*carried, (txt, is_code)] if txt.strip() else []
            cur_w = sum(
                _unit_w(ct, cc, units[uidx + 1] if (ci == len(cur) - 1 and uidx + 1 < len(units)) else (cur[ci + 1] if ci + 1 < len(cur) else None))
                for ci, (ct, cc) in enumerate(cur)
            )
        else:
            cur.append((txt, is_code))
            cur_w += uw
    if cur and not cur[-1][1] and not cur[-1][0].strip():
        cur.pop()
    if cur:
        lines_out.append(cur)

    # Coalesce adjacent prose tokens on each wrapped line.
    merged_lines: List[List[Tuple[str, bool]]] = []
    for segs in lines_out:
        merged: List[Tuple[str, bool]] = []
        for t, c in segs:
            if merged and not c and not merged[-1][1]:
                merged[-1] = (merged[-1][0] + t, False)
            else:
                merged.append((t, c))
        if any(t.strip() for t, _ in merged):
            merged_lines.append(merged)
    return merged_lines


def _draw_inline_code_line(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    segments: Sequence[Tuple[str, bool]],
    body_font: ImageFont.ImageFont,
    mono_font: ImageFont.ImageFont,
    rng: random.Random,
    tracked: List[TrackedLine],
    *,
    bg_rgb: RGB,
    pill_bg: RGB,
    pill_border: RGB,
    preferred_rgb: Optional[RGB],
    max_rec_chars: int = 64,
) -> str:
    """Render mixed prose + monospace inline-code pills with 100% pixel-to-GT alignment."""
    full_gt = "".join(t for t, _ in segments).strip()
    if not full_gt or is_pure_separator(full_gt):
        return ""
    if len(segments) == 1 and not segments[0][1]:
        _draw_tracked_line(
            canvas,
            draw,
            pos,
            full_gt,
            body_font,
            rng,
            tracked,
            preferred_rgb=preferred_rgb,
            max_rec_chars=max_rec_chars,
        )
        return full_gt

    # Pick ink contrasting with BOTH card background and inline-code pill background.
    ink_candidates = [preferred_rgb] if preferred_rgb is not None else []
    ink_rgb = next(
        (
            c
            for c in ink_candidates
            if c is not None and wcag_contrast_ratio(c, bg_rgb) >= 4.5 and wcag_contrast_ratio(c, pill_bg) >= 4.0
        ),
        pick_contrasting_palette(pill_bg, rng, count=1, min_luma_diff=55.0)[0],
    )
    if wcag_contrast_ratio(ink_rgb, bg_rgb) < 4.5:
        ink_rgb = (18, 22, 28) if sum(bg_rgb) > 380 else (244, 246, 250)

    # Align mono baseline to body font baseline using ascent metrics.
    try:
        body_asc, _ = body_font.getmetrics()
        mono_asc, _ = mono_font.getmetrics()
        mono_dy = int(body_asc - mono_asc)
    except Exception:
        mono_dy = 0

    x_cur = float(pos[0])
    y_base = int(pos[1])
    char_xs: List[float] = [x_cur]
    min_x, min_y, max_x, max_y = float("inf"), float("inf"), float("-inf"), float("-inf")
    non_empty_segs = [(seg_txt, is_code) for seg_txt, is_code in segments if seg_txt]

    for s_idx, (seg_txt, is_code) in enumerate(non_empty_segs):
        fn = mono_font if is_code else body_font
        seg_y = y_base + (mono_dy if is_code else 0)
        next_seg = non_empty_segs[s_idx + 1] if s_idx + 1 < len(non_empty_segs) else None
        next_is_tight_punct = (
            is_code
            and next_seg is not None
            and (not next_seg[1])
            and next_seg[0][0] in _TIGHT_TRAILING_PUNCT
        )
        seg_len = float(draw.textlength(seg_txt, font=fn))
        if is_code:
            x_cur += 3.0
            bb = draw.textbbox((int(round(x_cur)), seg_y), seg_txt, font=fn)
            px0, py0 = bb[0] - 4, bb[1] - 2
            px1 = min(bb[2] + 1, max(bb[2], int(round(x_cur + seg_len)))) if next_is_tight_punct else (bb[2] + 4)
            py1 = bb[3] + 2
            draw.rounded_rectangle([(px0, py0), (px1, py1)], radius=4, fill=pill_bg, outline=pill_border, width=1)
            min_x = min(min_x, float(bb[0]))
            min_y = min(min_y, float(bb[1]))
            max_x = max(max_x, float(bb[2]))
            max_y = max(max_y, float(bb[3]))
        else:
            bb = draw.textbbox((int(round(x_cur)), seg_y), seg_txt, font=fn)
            if seg_txt.strip():
                min_x = min(min_x, float(bb[0]))
                min_y = min(min_y, float(bb[1]))
                max_x = max(max_x, float(bb[2]))
                max_y = max(max_y, float(bb[3]))

        for ci in range(len(seg_txt)):
            char_xs.append(x_cur + float(draw.textlength(seg_txt[: ci + 1], font=fn)))
        draw.text((int(round(x_cur)), seg_y), seg_txt, font=fn, fill=ink_rgb)
        trailing_gap = 0.0 if (not is_code or next_is_tight_punct) else 4.0
        x_cur += seg_len + trailing_gap

    if min_x == float("inf"):
        return ""
    _append_tracked_line_and_chunks(
        tracked=tracked,
        clean_txt=full_gt,
        full_box=(min_x, min_y, max_x, max_y),
        pos_x=float(pos[0]),
        char_x_fn=lambda idx: char_xs[min(idx, len(char_xs) - 1)],
        pad_x=4,
        pad_y=2,
        max_rec_chars=max_rec_chars,
        min_box_h=max(14.0, 0.72 * float(getattr(body_font, "size", 18) or 18)),
    )
    return full_gt


def _draw_pill_button_label(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    rng: random.Random,
    tracked: List[TrackedLine],
    *,
    pill_bg: RGB,
    pill_border: RGB,
    text_rgb: RGB,
    max_rec_chars: int = 64,
) -> int:
    """Draw a bordered UI pill button around `text` and return its right x-edge."""
    clean_txt = text.strip()
    if not clean_txt:
        return pos[0]
    probe = draw.textbbox(pos, clean_txt, font=font)
    px0, py0 = probe[0] - 10, probe[1] - 4
    px1, py1 = probe[2] + 10, probe[3] + 4
    draw.rounded_rectangle(
        [(px0, py0), (px1, py1)],
        radius=max(6, (py1 - py0) // 2),
        fill=pill_bg,
        outline=pill_border,
        width=1,
    )
    _draw_tracked_line(
        canvas,
        draw,
        pos,
        clean_txt,
        font,
        rng,
        tracked,
        preferred_rgb=text_rgb,
        pad_x=4,
        pad_y=2,
        allow_outline_fallback=False,
        max_rec_chars=max_rec_chars,
    )
    return px1


def _render_stamp_image(
    text: str,
    font: ImageFont.ImageFont,
    rng: random.Random,
) -> Tuple[Image.Image, List[TrackedLine]]:
    color_rgb = rng.choice([(175, 36, 36), (30, 72, 165), (120, 38, 145), (18, 118, 64)])
    color_rgba = (*color_rgb, 195)
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = 18, 10
    stamp = Image.new("RGBA", (tw + px * 2, th + py * 2), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp)
    sd.rounded_rectangle([(2, 2), (stamp.width - 3, stamp.height - 3)], radius=8, outline=color_rgba, width=3)
    draw_pos = (px - bbox[0], py - bbox[1])
    sd.text(draw_pos, text, font=font, fill=color_rgba)
    tb = sd.textbbox(draw_pos, text, font=font)
    q = _rect_to_quad(tb[0] - 4, tb[1] - 2, tb[2] + 4, tb[3] + 2)
    return stamp, [TrackedLine(text=text.strip(), points=q)]


# ---------------------------------------------------------------------------
# Scene renderers (each returns image, ground_truth, tracked_lines, font_families)
# ---------------------------------------------------------------------------


def _render_paper_doc(
    doc: DocumentContent,
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    max_width: int = 860,
    paper_rgb: RGB | None = None,
    allow_lines: bool = True,
    max_rec_chars: int = 64,
    min_body_size: int = 18,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    if paper_rgb is None:
        if rng.random() < 0.72:
            bg_rgb = rng.choice([(252, 252, 249), (247, 243, 234), (240, 242, 246), (250, 245, 228)])
        else:
            # Tinted colored paper flyers/forms (pastel yellow, pink, blue, mint, craft, dark card)
            bg_rgb = rng.choice(
                [
                    (244, 238, 210),
                    (226, 238, 248),
                    (248, 230, 234),
                    (226, 244, 232),
                    (42, 46, 56),
                    (28, 44, 34),
                ]
            )
    else:
        bg_rgb = paper_rgb

    palette = pick_contrasting_palette(bg_rgb, rng, count=2, min_luma_diff=55.0)
    title_rgb, body_rgb = palette[0], palette[1]
    per_line_rainbow = rng.random() < 0.05

    body_size = rng.randint(max(18, min_body_size), 25)
    title_size = body_size + rng.randint(4, 8)
    body_spec = _pick_font_spec(catalog, rng, styles, require_lowercase=(doc.task == "text" and rng.random() < 0.85))
    title_spec = _pick_font_spec(catalog, rng, styles)
    body_font = _load_pil_font(body_spec, body_size, rng=rng, prefer_bold=False)
    title_font = _load_pil_font(title_spec, title_size, rng=rng, prefer_bold=(rng.random() < 0.45))

    doc_clean = _adapt_doc(doc, title_spec, title_font, body_spec, body_font)

    margin_x = rng.randint(36, 56)
    margin_y = rng.randint(32, 50)
    usable_w = max_width - 2 * margin_x
    pdraw = ImageDraw.Draw(Image.new("RGB", (max_width, 60), bg_rgb))

    title_step = _measure_line_step(pdraw, title_font, title_size, min_mult=1.45, pad=8)
    body_step = _measure_line_step(pdraw, body_font, body_size, min_mult=1.42, pad=8)

    layout_lines: List[Tuple[str, ImageFont.ImageFont, int, bool]] = []
    if doc_clean.title:
        for wl in _wrap_text(pdraw, doc_clean.title, title_font, usable_w):
            layout_lines.append((wl, title_font, title_step, True))
        layout_lines.append(("", body_font, max(8, int(body_size * 0.45)), False))

    for raw_line in doc_clean.lines:
        if is_pure_separator(raw_line):
            continue
        for wl in _wrap_text(pdraw, raw_line, body_font, usable_w):
            layout_lines.append((wl, body_font, body_step, False))

    total_h = margin_y * 2 + sum(step for _, _, step, _ in layout_lines)
    canvas = make_paper_background(max_width, max(total_h, 140), rng, base_rgb=bg_rgb, allow_lines=allow_lines)
    draw = ImageDraw.Draw(canvas)

    tracked: List[TrackedLine] = []
    y = margin_y
    for text_line, font, step, is_title in layout_lines:
        if text_line.strip():
            pref = None if per_line_rainbow else (title_rgb if is_title else body_rgb)
            _draw_tracked_line(
                canvas,
                draw,
                (margin_x, y),
                text_line,
                font,
                rng,
                tracked,
                preferred_rgb=pref,
                max_rec_chars=max_rec_chars,
            )
        y += step

    return canvas, doc_clean.ground_truth, tracked, (title_spec.family, body_spec.family)


def _render_table_card(
    doc: DocumentContent,
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    dark_mode: bool = False,
    max_rec_chars: int = 64,
    min_font_size: int = 19,
    compact: bool = False,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    assert doc.table_rows is not None
    font_size = rng.randint(max(21 if compact else 19, min_font_size), 25)
    spec = _pick_font_spec(catalog, rng, styles)
    header_font = _load_pil_font(spec, font_size, rng=rng, prefer_bold=True)
    font = _load_pil_font(spec, font_size, rng=rng, prefer_bold=False)
    doc_clean = _adapt_doc(doc, spec, header_font, spec, font)
    rows = doc_clean.table_rows or []
    if compact and len(rows) > 4:
        rows = rows[:4]

    if dark_mode:
        bg_rgb = rng.choice([(20, 24, 34), (28, 30, 40), (18, 36, 38), (38, 22, 34)])
        header_bg = tuple(min(255, c + 20) for c in bg_rgb)
        border = tuple(min(255, c + 55) for c in bg_rgb)
    else:
        bg_rgb = rng.choice([(252, 252, 250), (247, 244, 236), (236, 244, 252), (242, 248, 238)])
        header_bg = tuple(max(0, c - 22) for c in bg_rgb)
        border = tuple(max(40, c - 130) for c in bg_rgb)

    pal_head = pick_contrasting_palette(header_bg, rng, count=2, min_luma_diff=55.0)
    pal_body = pick_contrasting_palette(bg_rgb, rng, count=2, min_luma_diff=55.0)
    per_cell_random = rng.random() < 0.05

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    num_cols = len(rows[0])
    col_widths = [0] * num_cols
    for r_idx, row in enumerate(rows):
        cell_font = header_font if r_idx == 0 else font
        for ci, cell in enumerate(row):
            bbox = probe.textbbox((0, 0), cell, font=cell_font)
            col_widths[ci] = max(col_widths[ci], (bbox[2] - bbox[0]) + 28)

    pad_x = 11 if compact else 14
    sample_bb = probe.textbbox((0, 0), "ЖдуgЙЁ№₽[]()/|Дд", font=header_font)
    sample_h = max(1, sample_bb[3] - sample_bb[1])
    row_h = max(int(font_size * (1.75 if compact else 1.95)), _measure_line_step(probe, header_font, font_size, pad=(10 if compact else 14)))
    y_text_off = max(4, (row_h - sample_h) // 2 - sample_bb[1])
    margin = rng.randint(20, 30) if compact else rng.randint(30, 48)
    width = margin * 2 + sum(col_widths)
    height = margin * 2 + row_h * len(rows)

    canvas = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(margin, margin), (margin + sum(col_widths), margin + row_h)], fill=header_bg)

    tracked: List[TrackedLine] = []
    full_grid = rng.random() < 0.75
    y = margin
    for r_idx, row in enumerate(rows):
        x = margin
        cell_font = header_font if r_idx == 0 else font
        for c_idx, cell in enumerate(row):
            cw = col_widths[c_idx]
            if full_grid:
                draw.rectangle([(x, y), (x + cw, y + row_h)], outline=border, width=1)
            elif r_idx == 0:
                draw.line([(x, y + row_h), (x + cw, y + row_h)], fill=border, width=2)
            pref = None if per_cell_random else (pal_head[0] if r_idx == 0 else pal_body[c_idx % len(pal_body)])
            _draw_tracked_line(
                canvas,
                draw,
                (x + pad_x, y + y_text_off),
                cell,
                cell_font,
                rng,
                tracked,
                preferred_rgb=pref,
                max_rec_chars=max_rec_chars,
            )
            x += cw
        y += row_h

    if not full_grid:
        draw.rectangle([(margin, margin), (margin + sum(col_widths), margin + row_h * len(rows))], outline=border, width=2)

    return canvas, format_markdown_table(rows), tracked, (spec.family,)


def _render_3d_game_backdrop(w: int, h: int, rng: random.Random, theme: str) -> Image.Image:
    """Render an authentic 3D-perspective game world backdrop."""
    palettes = {
        "fantasy_gold": ((34, 48, 72), (76, 60, 56), (22, 32, 28), (110, 145, 115)),
        "scifi_cyan": ((12, 20, 48), (44, 18, 66), (10, 18, 32), (42, 185, 225)),
        "retro_dark": ((22, 14, 42), (56, 22, 58), (12, 18, 28), (185, 95, 240)),
    }
    sky_top, sky_bot, ground_base, grid_col = palettes[theme]

    img = Image.new("RGB", (w, h), sky_top)
    d = ImageDraw.Draw(img)
    horizon_y = int(h * rng.uniform(0.38, 0.54))

    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        col = tuple(int(sky_top[i] * (1 - t) + sky_bot[i] * t) for i in range(3))
        d.line([(0, y), (w, y)], fill=col)

    sun_x = int(w * rng.uniform(0.25, 0.75))
    sun_r = int(min(w, h) * rng.uniform(0.08, 0.15))
    sun_col = tuple(min(255, c + 95) for c in sky_bot)
    d.ellipse([(sun_x - sun_r, horizon_y - sun_r), (sun_x + sun_r, horizon_y + sun_r)], fill=sun_col)

    poly = [(0, horizon_y)]
    step_x = max(30, w // 14)
    for x in range(0, w + step_x, step_x):
        peak = horizon_y - rng.randint(6, int(h * 0.12))
        poly.append((min(w, x), peak))
    poly.append((w, horizon_y))
    d.polygon(poly, fill=tuple(max(0, c - 12) for c in ground_base))

    d.rectangle([(0, horizon_y), (w, h)], fill=ground_base)
    vx = int(w * rng.uniform(0.35, 0.65))
    for k in range(-10, 11):
        d.line([(vx, horizon_y), (vx + int(k * w * 0.16), h)], fill=grid_col, width=1)
    for s in range(1, 10):
        t = (s / 10.0) ** 2.1
        gy = int(horizon_y + t * (h - horizon_y))
        d.line([(0, gy), (w, gy)], fill=grid_col, width=1)

    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 1.6)))
    d = ImageDraw.Draw(img)

    for _ in range(rng.randint(14, 26)):
        px, py = rng.randint(0, w), rng.randint(0, h)
        pr = rng.randint(2, 7)
        pcol = tuple(min(255, c + rng.randint(40, 100)) for c in grid_col)
        d.ellipse([(px - pr, py - pr), (px + pr, py + pr)], fill=pcol)

    if rng.random() < 0.8:
        d.rounded_rectangle([(18, 18), (168, 32)], radius=4, fill=(18, 22, 28), outline=(140, 150, 165), width=1)
        d.rounded_rectangle([(20, 20), (132, 30)], radius=3, fill=(212, 62, 68))
        d.rounded_rectangle([(18, 38), (144, 49)], radius=4, fill=(18, 22, 28), outline=(140, 150, 165), width=1)
        d.rounded_rectangle([(20, 40), (112, 47)], radius=3, fill=(62, 168, 228))
        rx, ry, rr = w - 48, 48, 26
        d.ellipse([(rx - rr, ry - rr), (rx + rr, ry + rr)], fill=(16, 22, 30), outline=grid_col, width=2)
        d.ellipse([(rx - 3, ry - 3), (rx + 3, ry + 3)], fill=(255, 220, 90))

    return img


def _render_game_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    desired_tilt_deg: float | None = None,
    max_rec_chars: int = 64,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    """Render an authentic 3D-world game screenshot with Contrasting random-color HUD/3D panels."""
    doc = generate_game_hud_doc(rng)
    title_spec = _pick_font_spec(catalog, rng, styles)
    body_spec = _pick_font_spec(catalog, rng, styles)
    body_size = rng.randint(19, 25)
    title_size = body_size + rng.randint(4, 8)
    body_font = _load_pil_font(body_spec, body_size, rng=rng, prefer_bold=False)
    title_font = _load_pil_font(title_spec, title_size, rng=rng, prefer_bold=True)
    doc_clean = _adapt_doc(doc, title_spec, title_font, body_spec, body_font)

    theme = rng.choice(["fantasy_gold", "scifi_cyan", "retro_dark"])
    panel_base = rng.choice([(22, 18, 16), (10, 20, 34), (16, 14, 30), (28, 22, 46), (24, 34, 28)])
    panel_rgba = (*panel_base, rng.randint(215, 238))
    border_col = random_saturated_rgb(rng, min_v=0.6, max_v=0.98)
    pal = pick_contrasting_palette(panel_base, rng, count=3, min_luma_diff=55.0)
    per_line_random = rng.random() < 0.25

    panel_w = rng.randint(620, 820)
    pdraw = ImageDraw.Draw(Image.new("RGB", (panel_w, 80)))
    usable_w = panel_w - 64
    g_title_step = _measure_line_step(pdraw, title_font, title_size, min_mult=1.50, pad=8)
    g_body_step = _measure_line_step(pdraw, body_font, body_size, min_mult=1.48, pad=8)
    lines_layout: List[Tuple[str, ImageFont.ImageFont, int, bool]] = []
    for wl in _wrap_text(pdraw, doc_clean.title, title_font, usable_w):
        lines_layout.append((wl, title_font, g_title_step, True))
    lines_layout.append(("", body_font, 10, False))
    for ln in doc_clean.lines:
        for wl in _wrap_text(pdraw, ln, body_font, usable_w):
            lines_layout.append((wl, body_font, g_body_step, False))

    panel_h = 56 + sum(s for _, _, s, _ in lines_layout)
    panel = Image.new("RGBA", (panel_w, panel_h), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    pd.rounded_rectangle([(2, 2), (panel_w - 3, panel_h - 3)], radius=12, fill=panel_rgba, outline=border_col, width=3)
    pd.rounded_rectangle([(7, 7), (panel_w - 8, panel_h - 8)], radius=9, outline=(*border_col, 110), width=1)

    panel_tracked: List[TrackedLine] = []
    ty = 26
    for idx, (txt, fnt, step, is_title) in enumerate(lines_layout):
        if txt.strip():
            # Blend composited panel base directly for pixel sampling
            pref = None if per_line_random else (pal[0] if is_title else pal[1 + (idx % 2)])
            _draw_tracked_line(
                panel,
                pd,
                (32, ty),
                txt,
                fnt,
                rng,
                panel_tracked,
                preferred_rgb=pref,
                force_shadow=True,
                max_rec_chars=max_rec_chars,
            )
        ty += step

    use_3d_panel = desired_tilt_deg is not None or rng.random() < 0.65
    if use_3d_panel:
        roll = desired_tilt_deg if desired_tilt_deg is not None else rng.uniform(-16.0, 16.0)
        yaw = rng.uniform(-28.0, 28.0)
        pitch = rng.uniform(-22.0, 22.0)
        pts = _flatten_lines(panel_tracked)
        panel_proj, pts_proj = project_3d_plane_with_points(
            panel,
            pts,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            fov_deg=50.0,
            fill_rgb=(0, 0, 0, 0),
            expand=True,
        )
        panel_tracked = _unflatten_lines(panel_tracked, pts_proj)
    else:
        panel_proj = panel

    world_w = max(panel_proj.width + rng.randint(120, 240), 820)
    world_h = max(panel_proj.height + rng.randint(140, 260), 500)
    world = _render_3d_game_backdrop(world_w, world_h, rng, theme=theme).convert("RGBA")

    px = (world_w - panel_proj.width) // 2 + rng.randint(-30, 30)
    py = (world_h - panel_proj.height) // 2 + rng.randint(-20, 20)
    px = max(20, min(world_w - panel_proj.width - 20, px))
    py = max(20, min(world_h - panel_proj.height - 20, py))
    world.alpha_composite(panel_proj, dest=(px, py))

    tracked = _translate_lines(panel_tracked, float(px), float(py))
    return world.convert("RGB"), doc_clean.ground_truth, tracked, (title_spec.family, body_spec.family)


# ---------------------------------------------------------------------------
# 9th Source Type: game_3d_shapes
# ---------------------------------------------------------------------------


def _draw_3d_box_shape(d: ImageDraw.ImageDraw, cx: int, cy: int, w: int, h: int, dx: int, dy: int, base: RGB) -> None:
    """Draw a 3-face extruded 3D prism/box with lit top, shaded front, and darker side."""
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    top_col = tuple(min(255, c + 44) for c in base)
    side_col = tuple(max(0, c - 46) for c in base)
    edge_col = tuple(max(0, c - 78) for c in base)

    # Top face
    if dy <= 0:
        top_poly = [(x0, y0), (x1, y0), (x1 + dx, y0 + dy), (x0 + dx, y0 + dy)]
        d.polygon(top_poly, fill=top_col, outline=edge_col)
    else:
        bot_poly = [(x0, y1), (x1, y1), (x1 + dx, y1 + dy), (x0 + dx, y1 + dy)]
        d.polygon(bot_poly, fill=side_col, outline=edge_col)

    # Side face
    if dx >= 0:
        side_poly = [(x1, y0), (x1 + dx, y0 + dy), (x1 + dx, y1 + dy), (x1, y1)]
    else:
        side_poly = [(x0 + dx, y0 + dy), (x0, y0), (x0, y1), (x0 + dx, y1 + dy)]
    d.polygon(side_poly, fill=side_col, outline=edge_col)

    # Front face
    d.rectangle([(x0, y0), (x1, y1)], fill=base, outline=edge_col, width=2)


def _draw_3d_sphere_shape(d: ImageDraw.ImageDraw, cx: int, cy: int, r: int, base: RGB) -> None:
    """Draw a shaded 3D sphere using concentric offset rings toward a specular highlight."""
    steps = 6
    for i in range(steps):
        t = i / max(1, steps - 1)
        rr = max(2, int(r * (1.0 - t * 0.68)))
        ox = int(-r * 0.24 * t)
        oy = int(-r * 0.24 * t)
        col = tuple(min(255, max(0, int(c * (0.68 + 0.52 * t) + 38 * (t ** 2)))) for c in base)
        d.ellipse([(cx + ox - rr, cy + oy - rr), (cx + ox + rr, cy + oy + rr)], fill=col)


def _draw_3d_pyramid_shape(d: ImageDraw.ImageDraw, cx: int, cy: int, w: int, h: int, skew: int, base: RGB) -> None:
    """Draw a shaded 2-facet 3D pyramid / crystal silhouette."""
    apex = (cx + skew, cy - h // 2)
    left_b = (cx - w // 2, cy + h // 2)
    mid_b = (cx + skew // 2, cy + h // 2 + h // 7)
    right_b = (cx + w // 2, cy + h // 2)
    lit = tuple(min(255, c + 36) for c in base)
    dark = tuple(max(0, c - 45) for c in base)
    d.polygon([apex, left_b, mid_b], fill=lit, outline=dark)
    d.polygon([apex, mid_b, right_b], fill=base, outline=dark)


def _boxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 8) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _render_game_3d_shapes_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    allow_tilted_tags: bool = True,
    max_rec_chars: int = 64,
    tilt_deg: float = 0.0,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    """Render a colorful 3D-rendered geometric game world filled with varied shapes and contrasting random text."""
    w = rng.randint(760, 980)
    h = rng.randint(520, 740)

    # Dynamic multi-tone 3D background (sky + converging perspective ground)
    sky_top = random_saturated_rgb(rng, min_v=0.14, max_v=0.88, min_s=0.25)
    sky_bot = random_saturated_rgb(rng, min_v=0.18, max_v=0.92, min_s=0.35)
    ground_base = random_saturated_rgb(rng, min_v=0.12, max_v=0.68, min_s=0.28)
    grid_col = pick_contrasting_palette(ground_base, rng, count=1, min_luma_diff=55.0)[0]

    world = Image.new("RGB", (w, h), sky_top)
    d = ImageDraw.Draw(world)
    horizon_y = int(h * rng.uniform(0.30, 0.55))
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        col = tuple(int(sky_top[i] * (1.0 - t) + sky_bot[i] * t) for i in range(3))
        d.line([(0, y), (w, y)], fill=col)

    d.rectangle([(0, horizon_y), (w, h)], fill=ground_base)
    vx = int(w * rng.uniform(0.25, 0.75))
    for k in range(-12, 13):
        d.line([(vx, horizon_y), (vx + int(k * w * 0.14), h)], fill=grid_col, width=rng.choice([1, 2]))
    for s in range(1, 11):
        t = (s / 11.0) ** 2.0
        gy = int(horizon_y + t * (h - horizon_y))
        d.line([(0, gy), (w, gy)], fill=grid_col, width=1)

    # Fill scene back-to-front with 22..38 random multicolored 3D & 2D shapes
    n_shapes = rng.randint(22, 38)
    for _ in range(n_shapes):
        kind = rng.choice(["box3d", "box3d", "sphere3d", "pyramid3d", "star_poly", "diamond", "ribbon"])
        col = random_saturated_rgb(rng, min_v=0.18, max_v=0.98, min_s=0.45)
        outline_col = tuple(max(0, c - 60) for c in col)
        cx = rng.randint(20, w - 20)
        cy = rng.randint(20, h - 20)
        if kind == "box3d":
            bw = rng.randint(44, 155)
            bh = rng.randint(36, 135)
            dx = rng.choice([-1, 1]) * rng.randint(14, 42)
            dy = rng.choice([-1, 1]) * rng.randint(12, 34)
            _draw_3d_box_shape(d, cx, cy, bw, bh, dx, dy, col)
        elif kind == "sphere3d":
            _draw_3d_sphere_shape(d, cx, cy, rng.randint(26, 78), col)
        elif kind == "pyramid3d":
            _draw_3d_pyramid_shape(d, cx, cy, rng.randint(52, 145), rng.randint(52, 135), rng.randint(-28, 28), col)
        elif kind == "star_poly":
            n_pts = rng.choice([5, 6, 7, 8])
            r_out = rng.randint(28, 76)
            r_in = int(r_out * rng.uniform(0.42, 0.65))
            rot0 = rng.uniform(0, 6.28)
            pts = []
            for i in range(n_pts * 2):
                ang = rot0 + i * math.pi / n_pts
                rad = r_out if i % 2 == 0 else r_in
                pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
            d.polygon(pts, fill=col, outline=outline_col)
        elif kind == "diamond":
            rw = rng.randint(30, 88)
            rh = rng.randint(28, 82)
            pts = [(cx, cy - rh), (cx + rw, cy), (cx, cy + rh), (cx - rw, cy)]
            d.polygon(pts, fill=col, outline=outline_col)
        else:
            # Tilted colored geometric bar / ribbon
            bw = rng.randint(80, 220)
            bh = rng.randint(16, 44)
            ang = rng.uniform(-0.7, 0.7)
            ca, sa = math.cos(ang), math.sin(ang)
            corners = [(-bw / 2, -bh / 2), (bw / 2, -bh / 2), (bw / 2, bh / 2), (-bw / 2, bh / 2)]
            pts = [(cx + px * ca - py * sa, cy + px * sa + py * ca) for px, py in corners]
            d.polygon(pts, fill=col, outline=outline_col)

    # Slight aerial glow/softness on shapes only ~35% of the time so shapes stay vivid & varied
    if rng.random() < 0.35:
        world = world.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))
        d = ImageDraw.Draw(world)

    n_texts = rng.randint(6, 12)
    raw_texts = generate_game_3d_texts(rng, count=n_texts + 3)

    tracked: List[TrackedLine] = []
    drawn_texts: List[str] = []
    used_fams: List[str] = []
    occupied: List[Tuple[int, int, int, int]] = []

    world_bg = world.convert("RGBA")
    text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wd = ImageDraw.Draw(text_layer)

    for item in raw_texts:
        if len(drawn_texts) >= n_texts:
            break
        spec = _pick_font_spec(catalog, rng, styles)
        fsize = rng.randint(20, 34)
        font = _load_pil_font(spec, fsize, rng=rng, prefer_bold=(rng.random() < 0.35))
        txt = adapt_text_to_font(item, spec, font).strip()
        if not txt or is_pure_separator(txt):
            continue

        # Decide between direct floating text over 3D shapes (~72%) vs tilted 3D plaque (~28%)
        use_3d_tag = allow_tilted_tags and rng.random() < 0.28
        max_sw = 2
        if not use_3d_tag:
            probe = wd.textbbox((0, 0), txt, font=font, stroke_width=max_sw)
            tw, th = (probe[2] - probe[0]) + 10, (probe[3] - probe[1]) + 10
            if tw >= w - 32 or th >= h - 32:
                continue
            placed_pos: Optional[Tuple[int, int]] = None
            for _ in range(36):
                cx = rng.randint(18, max(19, w - tw - 18))
                cy = rng.randint(18, max(19, h - th - 18))
                cand_box = (cx, cy, cx + tw, cy + th)
                if not any(_boxes_overlap(cand_box, ob, pad=10) for ob in occupied):
                    placed_pos = (cx - probe[0] + 5, cy - probe[1] + 5)
                    occupied.append(cand_box)
                    break
            if placed_pos is None:
                continue
            _draw_tracked_line(
                text_layer,
                wd,
                placed_pos,
                txt,
                font,
                rng,
                tracked,
                preferred_rgb=None,
                min_luma_diff=74.0,
                min_rgb_dist=84.0,
                pad_x=5,
                pad_y=3,
                force_shadow=(rng.random() < 0.45),
                max_outline_width=max_sw,
                max_rec_chars=max_rec_chars,
                sample_canvas=world_bg,
            )
            drawn_texts.append(txt)
            used_fams.append(spec.family)
        else:
            # 3D-tilted floating shape/badge with random background & random contrasting text color
            probe = wd.textbbox((0, 0), txt, font=font, stroke_width=max_sw)
            tw, th = probe[2] - probe[0], probe[3] - probe[1]
            tag_w, tag_h = tw + 34, th + 24
            if tag_w >= w - 60 or tag_h >= h - 60:
                continue
            tag_bg = random_saturated_rgb(rng, min_v=0.14, max_v=0.92, min_s=0.35)
            tag_border = pick_contrasting_palette(tag_bg, rng, count=1, min_luma_diff=65.0)[0]
            tag_img = Image.new("RGBA", (tag_w, tag_h), (0, 0, 0, 0))
            td = ImageDraw.Draw(tag_img)
            td.rounded_rectangle([(2, 2), (tag_w - 3, tag_h - 3)], radius=8, fill=(*tag_bg, 232), outline=tag_border, width=2)
            tag_lines: List[TrackedLine] = []
            _draw_tracked_line(
                tag_img,
                td,
                (17 - probe[0], 12 - probe[1]),
                txt,
                font,
                rng,
                tag_lines,
                min_luma_diff=74.0,
                min_rgb_dist=84.0,
                pad_x=4,
                max_outline_width=max_sw,
                max_rec_chars=max_rec_chars,
            )
            yaw = rng.uniform(-24.0, 24.0)
            pitch = rng.uniform(-20.0, 20.0)
            roll = rng.uniform(-22.0, 22.0)
            pts = _flatten_lines(tag_lines)
            proj_tag, proj_pts = project_3d_plane_with_points(
                tag_img,
                pts,
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                fov_deg=48.0,
                fill_rgb=(0, 0, 0, 0),
                expand=True,
            )
            if proj_tag.width >= w - 30 or proj_tag.height >= h - 30:
                continue
            placed_dest: Optional[Tuple[int, int]] = None
            for _ in range(36):
                px = rng.randint(14, max(15, w - proj_tag.width - 14))
                py = rng.randint(14, max(15, h - proj_tag.height - 14))
                cand_box = (px, py, px + proj_tag.width, py + proj_tag.height)
                if not any(_boxes_overlap(cand_box, ob, pad=10) for ob in occupied):
                    placed_dest = (px, py)
                    occupied.append(cand_box)
                    break
            if placed_dest is None:
                continue
            text_layer.alpha_composite(proj_tag, dest=placed_dest)
            moved = _translate_lines(_unflatten_lines(tag_lines, proj_pts), float(placed_dest[0]), float(placed_dest[1]))
            tracked.extend(moved)
            drawn_texts.append(txt)
            used_fams.append(spec.family)

    # Guarantee at least 1 text line even on tight random sizes
    if not drawn_texts:
        spec = _pick_font_spec(catalog, rng, styles)
        font = _load_pil_font(spec, 24, rng=rng, prefer_bold=True)
        fallback_txt = adapt_text_to_font(raw_texts[0], spec, font).strip() or "LEVEL 01"
        _draw_tracked_line(
            text_layer,
            wd,
            (32, 32),
            fallback_txt,
            font,
            rng,
            tracked,
            min_luma_diff=74.0,
            force_shadow=True,
            max_rec_chars=max_rec_chars,
            sample_canvas=world_bg,
        )
        drawn_texts.append(fallback_txt)
        used_fams.append(spec.family)

    if abs(tilt_deg % 360.0) >= 0.2:
        # Rotate background with reflection and transparent text layer without border reflection
        # so reflected corners never contain untracked mirrored ghost text.
        rot_bg, _ = _rotate_img_and_lines(
            world_bg, [], tilt_deg, fill_rgb=_sample_corner_rgb(world), border_mode="reflect"
        )
        rot_txt, tracked = _rotate_img_and_lines(
            text_layer, tracked, tilt_deg, fill_rgb=(0, 0, 0, 0), border_mode="constant"
        )
        out_img = Image.alpha_composite(rot_bg.convert("RGBA"), rot_txt).convert("RGB")
    else:
        out_img = Image.alpha_composite(world_bg, text_layer).convert("RGB")

    gt = "\n".join(drawn_texts)
    return out_img, gt, tracked, tuple(dict.fromkeys(used_fams))


def _fit_label_to_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    """Trim a sidebar/tree/tab label cleanly if it exceeds `max_width`."""
    out = text.strip()
    while len(out) > 4 and _text_width(draw, out, font) > max_width:
        out = out[:-1].rstrip()
    return out


def _render_web_ui_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    force_task: str | None = None,
    max_rec_chars: int = 64,
    compact: bool = False,
) -> Tuple[Image.Image, str, str, List[TrackedLine], Tuple[str, ...]]:
    use_table = force_task == "table" or (force_task is None and rng.random() < 0.22)
    dark_mode = rng.random() < 0.48
    if use_table:
        doc = generate_table_doc(rng)
        card, gt, tracked, fams = _render_table_card(
            doc,
            catalog,
            rng,
            styles,
            dark_mode=dark_mode,
            max_rec_chars=max_rec_chars,
            min_font_size=(20 if compact else 19),
        )
        return card, "table", gt, tracked, fams

    doc = generate_web_ui_doc(rng)
    sans_styles = ("01_ui_grotesk", "02_geometric_sans", "03_humanist_sans", "06_rounded_soft")
    mono_styles = ("11_code_mono", "12_terminal_receipt_mono")
    title_spec = _pick_font_spec(catalog, rng, styles)
    body_spec = _pick_font_spec(catalog, rng, styles, require_lowercase=True)
    small_spec = _pick_font_spec(catalog, rng, sans_styles, require_lowercase=True)
    mono_spec = _pick_font_spec(catalog, rng, mono_styles, require_lowercase=True)

    if compact:
        body_size = rng.randint(19, 23)
        title_size = max(body_size + 4, rng.randint(23, 28))
        small_size = rng.randint(18, 20)
    else:
        body_size = rng.randint(16, 22)
        title_size = max(body_size + 4, rng.randint(20, 27))
        small_size = rng.randint(15, 16)
    body_font = _load_pil_font(body_spec, body_size, rng=rng, prefer_bold=False)
    title_font = _load_pil_font(title_spec, title_size, rng=rng, prefer_bold=(rng.random() < 0.55))
    small_font = _load_pil_font(small_spec, small_size, rng=rng, prefer_bold=False)
    mono_font = _load_pil_font(mono_spec, max(13, body_size - 1), rng=rng, prefer_bold=False)
    adapted_title = adapt_text_to_font(doc.title, title_spec, title_font) if doc.title else ""

    if dark_mode:
        outer_bg = rng.choice([(15, 18, 28), (20, 22, 32), (16, 26, 32), (24, 24, 28)])
        card_bg = tuple(min(255, c + 12) for c in outer_bg)
        bar_col = tuple(min(255, c + 22) for c in outer_bg)
        sidebar_bg = tuple(min(255, c + 6) for c in card_bg)
        border_col = tuple(min(255, c + 42) for c in outer_bg)
        code_pill_bg = tuple(min(255, c + 24) for c in card_bg)
        code_pill_border = tuple(min(255, c + 46) for c in card_bg)
    else:
        outer_bg = rng.choice([(240, 244, 250), (246, 242, 236), (236, 242, 246)])
        card_bg = rng.choice([(255, 255, 255), (252, 250, 246), (248, 250, 253)])
        bar_col = tuple(max(0, c - 10) for c in card_bg)
        sidebar_bg = tuple(max(0, c - 6) for c in card_bg)
        border_col = tuple(max(0, c - 30) for c in card_bg)
        code_pill_bg = tuple(max(0, c - 12) for c in card_bg)
        code_pill_border = tuple(max(0, c - 32) for c in card_bg)

    pal = pick_contrasting_palette(card_bg, rng, count=2, min_luma_diff=55.0)
    muted_card_rgb = pick_muted_ui_color(card_bg, rng, min_cr=3.2)
    muted_bar_rgb = pick_muted_ui_color(bar_col, rng, min_cr=3.2)
    muted_side_rgb = pick_muted_ui_color(sidebar_bg, rng, min_cr=3.2)
    per_line_random = rng.random() < 0.05

    include_chrome = False if compact else (rng.random() < 0.88)
    has_sidebar = include_chrome and rng.random() < 0.78
    sidebar_items: List[Tuple[str, str, bool]] = []
    if has_sidebar:
        for idx, raw_lbl in enumerate(generate_ui_sidebar_items(rng, count=rng.randint(3, 5))):
            lbl = adapt_text_to_font(raw_lbl, small_spec, small_font).strip()
            if lbl:
                icon = rng.choice(("folder", "gear", "bullet", "plus", "triangle", "toggle"))
                is_muted = idx > 0 and rng.random() < 0.65
                sidebar_items.append((lbl, icon, is_muted))

    pdraw = ImageDraw.Draw(Image.new("RGB", (1160, 60)))
    max_side_w = max((_text_width(pdraw, lbl, small_font) for lbl, _, _ in sidebar_items), default=100)
    sidebar_w = min(280, max(195, max_side_w + 64)) if has_sidebar else 0
    if has_sidebar:
        sidebar_items = [
            (_fit_label_to_width(pdraw, lbl, small_font, sidebar_w - 54), icon, is_muted)
            for lbl, icon, is_muted in sidebar_items
        ]
        if compact:
            w = min(740, rng.randint(max(620, sidebar_w + 360), max(700, sidebar_w + 420)))
        else:
            w = min(980, rng.randint(max(780, sidebar_w + 480), max(940, sidebar_w + 620)))
    else:
        w = rng.randint(520, 660) if compact else rng.randint(760, 960)
    card_x0, card_y0, card_x1 = 22, 22, w - 22
    bar_h = 40 if include_chrome else 32

    main_x = card_x0 + sidebar_w + (28 if has_sidebar else 32)
    usable_w = max(320, card_x1 - 38 - main_x)

    top_prompt = ""
    if include_chrome:
        _, _, raw_prompt = generate_ide_chrome_items(rng)
        cand = adapt_text_to_font(raw_prompt, small_spec, small_font).strip()
        if cand:
            while len(cand) > 22 and pdraw.textbbox((0, 0), cand, font=small_font)[2] > (w - 280):
                cand = cand.rsplit(" ", 1)[0]
            top_prompt = cand

    subtitle_txt = adapt_text_to_font(
        f"v{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 9)} | ID {rng.randint(1000, 9999)} | {rng.choice(['Read-only', 'Synced', 'Обновлено'])}",
        small_spec,
        small_font,
    ).strip()

    footer_items: List[Tuple[str, str, bool]] = []
    if include_chrome:
        pill_candidates = ("Restart to Update →", "Conversations >")
        raw_footer = generate_ui_sidebar_items(rng, count=2)
        if rng.random() < 0.65:
            raw_footer[0] = rng.choice(pill_candidates)
        for fidx, raw_f in enumerate(raw_footer):
            fl = adapt_text_to_font(raw_f, small_spec, small_font).strip()
            if fl:
                use_pill = (fidx == 0) and ("→" in raw_f or ">" in raw_f or rng.random() < 0.45)
                footer_items.append((fl, rng.choice(("toggle", "gear", "plus", "bullet")), use_pill))

    title_step = _measure_line_step(pdraw, title_font, title_size, min_mult=1.60, pad=8)
    body_step = _measure_line_step(pdraw, body_font, body_size, min_mult=1.54, pad=8)
    small_step = _measure_line_step(pdraw, small_font, small_size, min_mult=1.68, pad=8)

    layout_rows: List[Tuple[List[Tuple[str, bool]], ImageFont.ImageFont, int, str]] = []
    for wl in _wrap_text(pdraw, adapted_title, title_font, usable_w):
        layout_rows.append(([(wl, False)], title_font, title_step, "title"))
    if include_chrome and subtitle_txt:
        layout_rows.append(([(subtitle_txt, False)], small_font, small_step, "muted_sub"))
        layout_rows.append(([], body_font, 12, "hr_divider"))
    else:
        layout_rows.append(([], body_font, 10, "spacer"))
    src_lines = doc.lines[:2] if compact else doc.lines
    for raw_ln in src_lines:
        if is_pure_separator(raw_ln):
            continue
        for seg_line in _wrap_inline_segments(pdraw, raw_ln, body_spec, body_font, mono_spec, mono_font, usable_w):
            layout_rows.append((seg_line, body_font, body_step, "body"))

    main_h = sum(s for _, _, s, _ in layout_rows)
    side_step = max(28, small_step + 4)
    side_h = len(sidebar_items) * side_step + 20
    footer_h = 42 if footer_items else 0
    h = max(240, card_y0 + bar_h + 24 + max(main_h, side_h) + footer_h + 36)

    canvas = Image.new("RGB", (w, h), outer_bg)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([(card_x0, card_y0), (card_x1, h - 22)], radius=14, fill=card_bg, outline=border_col, width=2)
    d.rectangle([(card_x0 + 2, card_y0 + 2), (card_x1 - 2, card_y0 + bar_h)], fill=bar_col)
    accent = random_saturated_rgb(rng, min_v=0.45, max_v=0.92)
    d.ellipse([(card_x0 + 18, card_y0 + 14), (card_x0 + 28, card_y0 + 24)], fill=accent)
    if include_chrome:
        _draw_ui_window_controls(d, card_x1 - 14, card_y0 + bar_h // 2, muted_bar_rgb)

    if has_sidebar:
        d.rectangle([(card_x0 + 2, card_y0 + bar_h + 1), (card_x0 + sidebar_w, h - 24 - footer_h)], fill=sidebar_bg)
        d.line([(card_x0 + sidebar_w, card_y0 + bar_h), (card_x0 + sidebar_w, h - 24 - footer_h)], fill=border_col, width=1)

    if footer_items:
        fy0 = h - 22 - footer_h
        d.line([(card_x0 + 2, fy0), (card_x1 - 2, fy0)], fill=border_col, width=1)

    # Vertical dotted minimap / scrollbar strip strictly outside text boxes
    _draw_ui_minimap_scrollbar(
        d,
        card_x1 - 16,
        card_y0 + bar_h + 12,
        h - 32 - footer_h,
        track_col=bar_col,
        thumb_col=border_col,
        dot_col=muted_card_rgb,
        rng=rng,
    )

    tracked: List[TrackedLine] = []
    gt_lines: List[str] = []

    if top_prompt:
        _draw_ui_label_with_optional_icon(
            canvas,
            d,
            (card_x0 + 68, card_y0 + max(8, (bar_h - small_size) // 2)),
            top_prompt,
            small_font,
            rng,
            tracked,
            bg_rgb=bar_col,
            preferred_rgb=muted_bar_rgb if rng.random() < 0.70 else None,
            icon_kind=rng.choice(("search", "folder", "triangle")),
            icon_rgb=muted_bar_rgb,
            min_luma_diff=42.0,
            min_rgb_dist=42.0,
            min_cr=3.2,
            allow_outline_fallback=False,
            max_rec_chars=max_rec_chars,
        )
        gt_lines.append(top_prompt)
    else:
        d.rounded_rectangle([(card_x0 + 38, card_y0 + 15), (card_x0 + 126, card_y0 + 21)], radius=3, fill=border_col)

    if has_sidebar:
        sy = card_y0 + bar_h + 18
        for lbl, icon, is_muted in sidebar_items:
            pref = muted_side_rgb if is_muted else pick_contrasting_palette(sidebar_bg, rng, count=1, min_luma_diff=55.0)[0]
            _draw_ui_label_with_optional_icon(
                canvas,
                d,
                (card_x0 + 42, sy),
                lbl,
                small_font,
                rng,
                tracked,
                bg_rgb=sidebar_bg,
                preferred_rgb=pref,
                icon_kind=icon,
                icon_rgb=muted_side_rgb if is_muted else accent,
                min_luma_diff=42.0 if is_muted else 55.0,
                min_rgb_dist=42.0 if is_muted else 72.0,
                min_cr=3.2 if is_muted else 4.5,
                allow_outline_fallback=not is_muted,
                max_rec_chars=max_rec_chars,
            )
            gt_lines.append(lbl)
            sy += side_step

    y = card_y0 + bar_h + 18
    for segs, fnt, step, kind in layout_rows:
        if kind == "hr_divider":
            d.line([(main_x, y + step // 2), (card_x1 - 30, y + step // 2)], fill=border_col, width=1)
            y += step
            continue
        if segs and any(t.strip() for t, _ in segs):
            if kind == "muted_sub":
                txt = "".join(t for t, _ in segs).strip()
                _draw_tracked_line(
                    canvas,
                    d,
                    (main_x, y),
                    txt,
                    fnt,
                    rng,
                    tracked,
                    preferred_rgb=muted_card_rgb,
                    min_luma_diff=42.0,
                    min_rgb_dist=42.0,
                    min_cr=3.2,
                    allow_outline_fallback=False,
                    max_rec_chars=max_rec_chars,
                )
                gt_lines.append(txt)
            else:
                pref = None if per_line_random else (pal[0] if kind == "title" else pal[1])
                drawn_gt = _draw_inline_code_line(
                    canvas,
                    d,
                    (main_x, y),
                    segs,
                    fnt,
                    mono_font,
                    rng,
                    tracked,
                    bg_rgb=card_bg,
                    pill_bg=code_pill_bg,
                    pill_border=code_pill_border,
                    preferred_rgb=pref,
                    max_rec_chars=max_rec_chars,
                )
                if drawn_gt:
                    gt_lines.append(drawn_gt)
        y += step

    if footer_items:
        fy = h - 22 - footer_h + max(8, (footer_h - small_size) // 2)
        fx = card_x0 + 44
        for fl, f_icon, use_pill in footer_items:
            fw = pdraw.textbbox((0, 0), fl, font=small_font)[2]
            if fx + fw + 30 >= card_x1 - 96:
                break
            if use_pill:
                pill_text_rgb = pal[0]
                end_x = _draw_pill_button_label(
                    canvas,
                    d,
                    (fx, fy),
                    fl,
                    small_font,
                    rng,
                    tracked,
                    pill_bg=bar_col,
                    pill_border=border_col,
                    text_rgb=pill_text_rgb,
                    max_rec_chars=max_rec_chars,
                )
                fx = end_x + 36
            else:
                _draw_ui_label_with_optional_icon(
                    canvas,
                    d,
                    (fx, fy),
                    fl,
                    small_font,
                    rng,
                    tracked,
                    bg_rgb=card_bg,
                    preferred_rgb=muted_card_rgb,
                    icon_kind=f_icon,
                    icon_rgb=muted_card_rgb,
                    min_luma_diff=42.0,
                    min_rgb_dist=42.0,
                    min_cr=3.2,
                    allow_outline_fallback=False,
                    max_rec_chars=max_rec_chars,
                )
                fx += fw + 58
            gt_lines.append(fl)
        _draw_ui_action_icons(d, card_x1 - 76, h - 22 - footer_h // 2, muted_card_rgb, card_bg)

    fams = tuple(dict.fromkeys([title_spec.family, body_spec.family, small_spec.family, mono_spec.family]))
    return canvas, "text", "\n".join(gt_lines), tracked, fams


def _render_terminal_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    max_rec_chars: int = 64,
    compact: bool = False,
    dark_mode: Optional[bool] = None,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    doc = generate_terminal_doc(rng)
    spec = _pick_font_spec(catalog, rng, styles, require_lowercase=True)
    if compact:
        font_size = rng.randint(19, 22)
        small_size = rng.randint(18, 20)
    else:
        font_size = rng.randint(16, 21)
        small_size = rng.randint(15, 16)
    title_font = _load_pil_font(spec, max(15, font_size - 1), rng=rng, prefer_bold=(rng.random() < 0.4))
    body_font = _load_pil_font(spec, font_size, rng=rng, prefer_bold=False)
    small_font = _load_pil_font(spec, small_size, rng=rng, prefer_bold=False)
    doc_clean = _adapt_doc(doc, spec, title_font, spec, body_font)

    if dark_mode is None:
        dark_mode = rng.random() < 0.68
    if dark_mode:
        bg = rng.choice([(13, 17, 23), (24, 26, 34), (22, 16, 32), (16, 30, 26)])
        bar = tuple(min(255, c + 16) for c in bg)
        tree_bg = tuple(min(255, c + 7) for c in bg)
        border = tuple(min(255, c + 36) for c in bg)
    else:
        bg = rng.choice([(248, 250, 252), (244, 242, 232), (255, 255, 255)])
        bar = tuple(max(0, c - 18) for c in bg)
        tree_bg = tuple(max(0, c - 8) for c in bg)
        border = tuple(max(0, c - 32) for c in bg)

    pal_bar = pick_contrasting_palette(bar, rng, count=1, min_luma_diff=55.0)
    pal_body = pick_contrasting_palette(bg, rng, count=4, min_luma_diff=55.0)
    muted_bg_rgb = pick_muted_ui_color(bg, rng, min_cr=3.2)
    muted_bar_rgb = pick_muted_ui_color(bar, rng, min_cr=3.2)
    muted_tree_rgb = pick_muted_ui_color(tree_bg, rng, min_cr=3.2)

    include_chrome = rng.random() < 0.88
    has_tree = include_chrome and rng.random() < (0.15 if compact else 0.68)
    pdraw = ImageDraw.Draw(Image.new("RGB", (1160, 60)))

    raw_tabs, raw_files, raw_status = generate_ide_chrome_items(rng)
    tabs = [adapt_text_to_font(t, spec, small_font).strip() for t in (raw_tabs[:2] if compact else raw_tabs)] if include_chrome else []
    tabs = [t for t in tabs if t]
    tree_files = [adapt_text_to_font(f, spec, small_font).strip() for f in (raw_files[:4] if compact else raw_files)] if has_tree else []
    tree_files = [f for f in tree_files if f]
    status_txt = adapt_text_to_font(raw_status, spec, small_font).strip() if include_chrome else ""

    max_tree_w = max((_text_width(pdraw, f, small_font) for f in tree_files), default=100)
    tree_w = min(290, max(195, max_tree_w + 58)) if has_tree else 0
    if has_tree:
        tree_files = [_fit_label_to_width(pdraw, f, small_font, tree_w - 46) for f in tree_files]
        if compact:
            w = min(740, rng.randint(max(620, tree_w + 360), max(700, tree_w + 420)))
        else:
            w = min(980, rng.randint(max(780, tree_w + 480), max(950, tree_w + 640)))
    else:
        w = rng.randint(540, 660) if compact else rng.randint(760, 960)

    main_x = (tree_w + 26) if has_tree else 28
    usable_w = max(320, w - main_x - 40)
    if status_txt:
        while len(status_txt) > 22 and pdraw.textbbox((0, 0), status_txt, font=small_font)[2] > (w - 90):
            status_txt = status_txt.rsplit(" ", 1)[0]

    lines_wrapped: List[Tuple[str, RGB, bool]] = []
    src_lines = doc_clean.lines[:2] if compact else doc_clean.lines
    for idx, ln in enumerate(src_lines):
        if is_pure_separator(ln):
            continue
        col = pal_body[idx % len(pal_body)]
        for wl in _wrap_text(pdraw, ln, body_font, usable_w):
            lines_wrapped.append((wl, col, False))
    if include_chrome and not compact:
        hint_line = adapt_text_to_font(
            f"# hint: max_len=64 | profile={rng.choice(['balanced', 'v2_ui_clean'])} | status=OK",
            spec,
            small_font,
        ).strip()
        if hint_line:
            for wl in _wrap_text(pdraw, hint_line, small_font, usable_w):
                lines_wrapped.append((wl, muted_bg_rgb, True))

    top_h = 38 + (30 if tabs else 0)
    status_h = 30 if status_txt else 0
    step = _measure_line_step(pdraw, body_font, font_size, min_mult=1.55, pad=8)
    tree_step = max(26, _measure_line_step(pdraw, small_font, small_size, min_mult=1.75, pad=8))
    body_h = max(len(lines_wrapped) * step + 20, len(tree_files) * tree_step + 20)
    h = max(220, top_h + 18 + body_h + status_h + 16)

    canvas = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(canvas)
    d.rectangle([(0, 0), (w, 38)], fill=bar)
    for cx, ccol in ((22, (255, 95, 86)), (42, (255, 189, 46)), (62, (39, 201, 63))):
        d.ellipse([(cx - 6, 13), (cx + 6, 25)], fill=ccol)
    _draw_ui_window_controls(d, w - 14, 19, muted_bar_rgb)

    if tabs:
        d.rectangle([(0, 38), (w, top_h)], fill=tree_bg)
        d.line([(0, top_h), (w, top_h)], fill=border, width=1)
    if has_tree:
        d.rectangle([(0, top_h + 1), (tree_w, h - status_h)], fill=tree_bg)
        d.line([(tree_w, top_h), (tree_w, h - status_h)], fill=border, width=1)
    if status_txt:
        d.rectangle([(0, h - status_h), (w, h)], fill=bar)
        d.line([(0, h - status_h), (w, h - status_h)], fill=border, width=1)

    _draw_ui_minimap_scrollbar(
        d,
        w - 16,
        top_h + 10,
        h - status_h - 10,
        track_col=bar,
        thumb_col=border,
        dot_col=muted_bg_rgb,
        rng=rng,
    )

    tracked: List[TrackedLine] = []
    gt_lines: List[str] = []

    if doc_clean.title.strip():
        t_txt = doc_clean.title.strip()
        while len(t_txt) > 8 and pdraw.textbbox((0, 0), t_txt, font=title_font)[2] > (w - 190):
            t_txt = t_txt[:-1]
        if t_txt.strip():
            _draw_tracked_line(
                canvas, d, (84, 9), t_txt, title_font, rng, tracked, preferred_rgb=pal_bar[0], max_rec_chars=max_rec_chars
            )
            gt_lines.append(t_txt.strip())

    if tabs:
        tx = 32
        for tidx, tab_lbl in enumerate(tabs):
            tw = _text_width(pdraw, tab_lbl, small_font)
            if tx + tw >= w - 32:
                break
            is_muted = tidx > 0
            tab_rgb = muted_bar_rgb if is_muted else pal_body[0]
            _draw_ui_label_with_optional_icon(
                canvas,
                d,
                (tx, 43),
                tab_lbl,
                small_font,
                rng,
                tracked,
                bg_rgb=tree_bg,
                preferred_rgb=tab_rgb,
                icon_kind=("folder" if tidx == 0 else "bullet"),
                icon_rgb=muted_bar_rgb if is_muted else pal_body[0],
                min_luma_diff=42.0 if is_muted else 55.0,
                min_rgb_dist=42.0 if is_muted else 72.0,
                min_cr=3.2 if is_muted else 4.5,
                allow_outline_fallback=not is_muted,
                max_rec_chars=max_rec_chars,
            )
            gt_lines.append(tab_lbl)
            tx += tw + 54

    if tree_files:
        fy = top_h + 12
        for fidx, flbl in enumerate(tree_files):
            is_muted = fidx > 0 and rng.random() < 0.60
            f_rgb = muted_tree_rgb if is_muted else pal_body[1 % len(pal_body)]
            _draw_ui_label_with_optional_icon(
                canvas,
                d,
                (34, fy),
                flbl,
                small_font,
                rng,
                tracked,
                bg_rgb=tree_bg,
                preferred_rgb=f_rgb,
                icon_kind=rng.choice(("triangle", "folder", "bullet", "plus")),
                icon_rgb=muted_tree_rgb if is_muted else pal_body[0],
                min_luma_diff=42.0 if is_muted else 55.0,
                min_rgb_dist=42.0 if is_muted else 72.0,
                min_cr=3.2 if is_muted else 4.5,
                allow_outline_fallback=not is_muted,
                max_rec_chars=max_rec_chars,
            )
            gt_lines.append(flbl)
            fy += tree_step

    y = top_h + 14
    per_line_random = rng.random() < 0.08
    for txt, col, is_muted_hint in lines_wrapped:
        if txt.strip():
            if is_muted_hint:
                _draw_tracked_line(
                    canvas,
                    d,
                    (main_x, y),
                    txt,
                    small_font,
                    rng,
                    tracked,
                    preferred_rgb=muted_bg_rgb,
                    min_luma_diff=42.0,
                    min_rgb_dist=42.0,
                    min_cr=3.2,
                    allow_outline_fallback=False,
                    max_rec_chars=max_rec_chars,
                )
            else:
                _draw_tracked_line(
                    canvas,
                    d,
                    (main_x, y),
                    txt,
                    body_font,
                    rng,
                    tracked,
                    preferred_rgb=(None if per_line_random else col),
                    max_rec_chars=max_rec_chars,
                )
            gt_lines.append(txt.strip())
        y += step

    if status_txt:
        _draw_ui_label_with_optional_icon(
            canvas,
            d,
            (32, h - status_h + 6),
            status_txt,
            small_font,
            rng,
            tracked,
            bg_rgb=bar,
            preferred_rgb=muted_bar_rgb if rng.random() < 0.65 else pal_bar[0],
            icon_kind=rng.choice(("gear", "search", "toggle", "triangle")),
            icon_rgb=muted_bar_rgb,
            min_luma_diff=42.0,
            min_rgb_dist=42.0,
            min_cr=3.2,
            allow_outline_fallback=False,
            max_rec_chars=max_rec_chars,
        )
        gt_lines.append(status_txt)

    return canvas, "\n".join(gt_lines), tracked, (spec.family,)


def _render_receipt_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    max_rec_chars: int = 64,
    min_font_size: int = 19,
    compact: bool = False,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    doc = generate_receipt_doc(rng) if rng.random() < 0.65 else generate_label_doc(rng)
    spec = _pick_font_spec(catalog, rng, styles, require_lowercase=True)
    if compact:
        font_size = rng.randint(max(20, min_font_size), 25)
        tape_w = rng.randint(390, 445)
    else:
        font_size = rng.randint(max(19, min_font_size), 24)
        tape_w = rng.randint(460, 560)
    title_font = _load_pil_font(spec, font_size + 2, rng=rng, prefer_bold=True)
    body_font = _load_pil_font(spec, font_size, rng=rng, prefer_bold=False)
    doc_clean = _adapt_doc(doc, spec, title_font, spec, body_font)

    bg_rgb = rng.choice([(250, 250, 246), (242, 243, 245), (248, 244, 232), (240, 246, 228)])

    # Dark monochrome thermal ink with realistic density variation (never neon purple/green)
    if rng.random() < 0.15:
        base_ink: RGB = (rng.randint(16, 28), rng.randint(24, 40), rng.randint(58, 86))
    else:
        v = rng.randint(18, 56)
        base_ink = (v, v + rng.randint(0, 4), v + rng.randint(0, 8))
    if wcag_contrast_ratio(base_ink, bg_rgb) < 4.5:
        base_ink = (20, 22, 26)

    pdraw = ImageDraw.Draw(Image.new("RGB", (tape_w, 60)))
    t_step = _measure_line_step(pdraw, title_font, font_size + 2, min_mult=(1.38 if compact else 1.45), pad=(4 if compact else 6))
    b_step = _measure_line_step(pdraw, body_font, font_size, min_mult=(1.35 if compact else 1.42), pad=(4 if compact else 6))

    side_pad = 24 if compact else 28
    layout: List[Tuple[str, ImageFont.ImageFont, int, bool]] = []
    gt_lines: List[str] = []
    for wl in _wrap_text(pdraw, doc_clean.title, title_font, tape_w - side_pad * 2):
        if not is_pure_separator(wl):
            layout.append((wl, title_font, t_step, False))
    layout.append(("", body_font, 12 if compact else 14, True))
    for ln in doc_clean.lines:
        if is_pure_separator(ln):
            continue
        if ln.startswith("ИТОГО:") or ln.startswith("ИТОГ:"):
            layout.append(("", body_font, 12 if compact else 14, True))
        for wl in _wrap_text(pdraw, ln, body_font, tape_w - side_pad * 2):
            if not is_pure_separator(wl):
                layout.append((wl, body_font, b_step, False))

    tape_h = (52 if compact else 72) + sum(s for _, _, s, _ in layout) + (58 if compact else 74)
    tape = make_paper_background(tape_w, tape_h, rng, base_rgb=bg_rgb, allow_lines=False)
    td = ImageDraw.Draw(tape)

    tracked: List[TrackedLine] = []
    y = 22 if compact else 30
    for txt, fnt, step, is_sep in layout:
        if is_sep:
            _draw_receipt_separator(td, side_pad, tape_w - side_pad, y + step // 2, base_ink, rng)
        elif txt.strip():
            delta = rng.randint(-8, 16)
            line_ink: RGB = tuple(max(0, min(255, c + delta)) for c in base_ink)  # type: ignore[assignment]
            if wcag_contrast_ratio(line_ink, bg_rgb) < 4.5:
                line_ink = base_ink
            _draw_tracked_line(
                tape,
                td,
                (side_pad, y),
                txt,
                fnt,
                rng,
                tracked,
                preferred_rgb=line_ink,
                allow_outline_fallback=False,
                max_rec_chars=max_rec_chars,
            )
            gt_lines.append(txt.strip())
        y += step

    # Visual-only 1D barcode + monochrome QR block distractor strictly outside TrackedLine GT
    qr_size = 44 if compact else 52
    qr_x = tape_w - side_pad - qr_size
    qr_y = tape_h - qr_size - 14
    _draw_qr_distractor(td, qr_x, qr_y, qr_size, base_ink, bg_rgb, rng)

    bx = side_pad + 4
    by0, by1 = tape_h - (46 if compact else 54), tape_h - (16 if compact else 20)
    while bx < qr_x - 24:
        bw = rng.choice([2, 3, 5])
        td.rectangle([(bx, by0), (bx + bw, by1)], fill=base_ink)
        bx += bw + rng.choice([2, 4, 6])

    return tape, "\n".join(gt_lines), tracked, (spec.family,)


def _render_messenger_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    max_rec_chars: int = 64,
    compact: bool = False,
    dark_mode: Optional[bool] = None,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    doc = generate_messenger_doc(rng)
    mono_styles = ("11_code_mono", "12_terminal_receipt_mono")
    spec = _pick_font_spec(catalog, rng, styles, require_lowercase=True)
    mono_spec = _pick_font_spec(catalog, rng, mono_styles, require_lowercase=True)
    font_size = rng.randint(18, 23) if compact else rng.randint(16, 22)
    title_font = _load_pil_font(spec, font_size + 3, rng=rng, prefer_bold=True)
    body_font = _load_pil_font(spec, font_size, rng=rng, prefer_bold=False)
    mono_font = _load_pil_font(mono_spec, max(14, font_size - 1), rng=rng, prefer_bold=False)
    adapted_title = adapt_text_to_font(doc.title, spec, title_font)

    if dark_mode is None:
        dark_mode = rng.random() < 0.48
    if dark_mode:
        bg = rng.choice([(18, 24, 34), (24, 20, 36), (14, 30, 30)])
        header_bg = tuple(min(255, c + 14) for c in bg)
        bubble_in = tuple(min(255, c + 24) for c in bg)
        bubble_out = random_saturated_rgb(rng, min_v=0.22, max_v=0.45, min_s=0.45)
        border_col = tuple(min(255, c + 42) for c in bg)
    else:
        bg = rng.choice([(232, 238, 245), (240, 236, 244)])
        header_bg = (255, 255, 255)
        bubble_in = (255, 255, 255)
        bubble_out = rng.choice([(218, 242, 212), (212, 232, 252), (246, 228, 238)])
        border_col = tuple(max(0, c - 26) for c in bg)

    per_line_random = rng.random() < 0.08
    head_ink = pick_contrasting_palette(header_bg, rng, count=1, min_luma_diff=55.0)[0]
    muted_head = pick_muted_ui_color(header_bg, rng, min_cr=3.2)

    w = rng.randint(580, 740) if compact else rng.randint(720, 960)
    pdraw = ImageDraw.Draw(Image.new("RGB", (w, 60)))
    adapted_title = _fit_label_to_width(pdraw, adapted_title, title_font, max(120, w - 112))
    usable_w = w - 130
    blocks: List[Tuple[List[List[Tuple[str, bool]]], RGB]] = []
    for idx, ln in enumerate(doc.lines):
        if is_pure_separator(ln):
            continue
        bub = bubble_in if idx < 2 else bubble_out
        blocks.append((_wrap_inline_segments(pdraw, ln, spec, body_font, mono_spec, mono_font, usable_w), bub))

    step = _measure_line_step(pdraw, body_font, font_size, min_mult=1.45, pad=6)
    h = 96 + sum(len(lines) * step + 26 for lines, _ in blocks)
    canvas = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(canvas)
    d.rectangle([(0, 0), (w, 54)], fill=header_bg)
    d.line([(0, 54), (w, 54)], fill=border_col, width=1)
    _draw_ui_action_icons(d, w - 68, 27, muted_head, header_bg)

    tracked: List[TrackedLine] = []
    gt_lines: List[str] = []
    if adapted_title.strip():
        _draw_tracked_line(
            canvas, d, (24, 14), adapted_title, title_font, rng, tracked, preferred_rgb=head_ink, max_rec_chars=max_rec_chars
        )
        gt_lines.append(adapted_title.strip())

    y = 72
    for idx, (lines, bub_col) in enumerate(blocks):
        bh = len(lines) * step + 14
        x0 = 24 if idx < 2 else 74
        x1 = w - 74 if idx < 2 else w - 24
        d.rounded_rectangle([(x0, y), (x1, y + bh)], radius=12, fill=bub_col)
        bub_ink = None if per_line_random else pick_contrasting_palette(bub_col, rng, count=1, min_luma_diff=55.0)[0]
        pill_bg = tuple(min(255, c + 16) for c in bub_col) if sum(bub_col) < 380 else tuple(max(0, c - 14) for c in bub_col)
        pill_border = tuple(min(255, c + 36) for c in bub_col) if sum(bub_col) < 380 else tuple(max(0, c - 34) for c in bub_col)
        ly = y + 7
        for segs in lines:
            drawn_gt = _draw_inline_code_line(
                canvas,
                d,
                (x0 + 16, ly),
                segs,
                body_font,
                mono_font,
                rng,
                tracked,
                bg_rgb=bub_col,
                pill_bg=pill_bg,
                pill_border=pill_border,
                preferred_rgb=bub_ink,
                max_rec_chars=max_rec_chars,
            )
            if drawn_gt:
                gt_lines.append(drawn_gt)
            ly += step
        y += bh + 12
    fams = tuple(dict.fromkeys([spec.family, mono_spec.family]))
    return canvas, "\n".join(gt_lines), tracked, fams


# ---------------------------------------------------------------------------
# Composition, 3D backdrop projection, and main entry point
# ---------------------------------------------------------------------------


def _project_object_onto_3d_backdrop(
    obj_img: Image.Image,
    obj_lines: Sequence[TrackedLine],
    backdrop_fn,
    rng: random.Random,
    roll_deg: float,
    yaw_deg: float,
    pitch_deg: float,
    margin_px: int = 56,
) -> Tuple[Image.Image, List[TrackedLine]]:
    """Composite rotated object onto 3D desk/room plane, project together, crop cleanly, and track quads."""
    obj_rgba = obj_img.convert("RGBA")
    obj_rgba, rot_lines = _rotate_img_and_lines(obj_rgba, obj_lines, roll_deg, fill_rgb=(0, 0, 0, 0))

    ow, oh = obj_rgba.size
    pad = max(140, int(max(ow, oh) * 0.42))
    big_w, big_h = ow + pad * 2, oh + pad * 2
    plane, bg_rgb = backdrop_fn(big_w, big_h, rng)
    plane_rgba = plane.convert("RGBA")

    alpha_mask = obj_rgba.getchannel("A")
    shadow_layer = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    shadow_solid = Image.new("RGBA", (ow, oh), (10, 10, 14, 115))
    shadow_layer.paste(shadow_solid, (0, 0), mask=alpha_mask)
    shadow_full = Image.new("RGBA", (big_w, big_h), (0, 0, 0, 0))
    shadow_full.paste(shadow_layer, (pad + 7, pad + 10))
    shadow_full = shadow_full.filter(ImageFilter.GaussianBlur(radius=6.0))

    plane_rgba = Image.alpha_composite(plane_rgba, shadow_full)
    plane_rgba.alpha_composite(obj_rgba, dest=(pad, pad))
    lines_on_plane = _translate_lines(rot_lines, float(pad), float(pad))

    # Project desk + object + outer boundary corners together in one exact 3D pass
    obj_corners: List[Point2D] = [(pad, pad), (pad + ow, pad), (pad + ow, pad + oh), (pad, pad + oh)]
    all_pts = obj_corners + _flatten_lines(lines_on_plane)
    projected, proj_all_pts = project_3d_plane_with_points(
        plane_rgba.convert("RGB"),
        all_pts,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=0.0,
        fov_deg=48.0,
        fill_rgb=bg_rgb,
        expand=False,
        border_mode="reflect",
    )
    proj_corners = proj_all_pts[:4]
    proj_lines = _unflatten_lines(lines_on_plane, proj_all_pts[4:])

    us = [p[0] for p in proj_corners]
    vs = [p[1] for p in proj_corners]
    x0 = max(12, int(math.floor(min(us))) - margin_px)
    y0 = max(12, int(math.floor(min(vs))) - margin_px)
    x1 = min(big_w - 12, int(math.ceil(max(us))) + margin_px)
    y1 = min(big_h - 12, int(math.ceil(max(vs))) + margin_px)
    cropped = projected.crop((x0, y0, max(x0 + 64, x1), max(y0 + 64, y1)))
    return cropped, _translate_lines(proj_lines, -float(x0), -float(y0))


def _compose_two_panel_mixed(
    main_img: Image.Image,
    main_gt: str,
    main_lines: Sequence[TrackedLine],
    fams1: Sequence[str],
    sec_img: Image.Image,
    sec_gt: str,
    sec_lines: Sequence[TrackedLine],
    fams2: Sequence[str],
    bg_rgb: RGB,
    rng: random.Random,
    *,
    pad: int = 24,
    use_paper_bg: bool = False,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    """Rotate two domain-matched panels to distinct angles and compose without box overlaps."""
    sec_angle = rng.choice([180.0, 90.0, 270.0, _sample_arbitrary_angle(rng, 15.0)])
    main_angle = rng.choice([0.0, _sample_arbitrary_angle(rng, 8.0), 180.0])
    if abs(main_angle - 180.0) < 1e-3 and abs(sec_angle - 180.0) < 1e-3:
        sec_angle = 0.0

    sec_rot, sec_lines_rot = _rotate_img_and_lines(sec_img, sec_lines, sec_angle, fill_rgb=bg_rgb)
    main_rot, main_lines_rot = _rotate_img_and_lines(main_img, main_lines, main_angle, fill_rgb=bg_rgb)

    stack_max = max(max(main_rot.width, sec_rot.width) + pad * 2, main_rot.height + sec_rot.height + pad * 3)
    sbs_max = max(main_rot.width + sec_rot.width + pad * 3, max(main_rot.height, sec_rot.height) + pad * 2)
    side_by_side = (sbs_max < stack_max) and (main_rot.width + sec_rot.width + pad * 3 <= 960)
    if side_by_side:
        canvas_w = main_rot.width + sec_rot.width + pad * 3
        canvas_h = max(main_rot.height, sec_rot.height) + pad * 2
    else:
        canvas_w = max(main_rot.width, sec_rot.width) + pad * 2
        canvas_h = main_rot.height + sec_rot.height + pad * 3

    if use_paper_bg:
        canvas = make_paper_background(canvas_w, canvas_h, rng, base_rgb=bg_rgb, allow_lines=False)
    else:
        canvas = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)

    sec_first = rng.random() < 0.45
    tracked: List[TrackedLine] = []
    if side_by_side:
        if sec_first:
            sx0, sy0 = pad, (canvas_h - sec_rot.height) // 2
            mx0, my0 = pad * 2 + sec_rot.width, (canvas_h - main_rot.height) // 2
        else:
            mx0, my0 = pad, (canvas_h - main_rot.height) // 2
            sx0, sy0 = pad * 2 + main_rot.width, (canvas_h - sec_rot.height) // 2
    else:
        if sec_first:
            sx0, sy0 = (canvas_w - sec_rot.width) // 2, pad
            mx0, my0 = (canvas_w - main_rot.width) // 2, pad * 2 + sec_rot.height
        else:
            mx0, my0 = (canvas_w - main_rot.width) // 2, pad
            sx0, sy0 = (canvas_w - sec_rot.width) // 2, pad * 2 + main_rot.height

    if sec_first:
        canvas.paste(sec_rot, (sx0, sy0))
        canvas.paste(main_rot, (mx0, my0))
        tracked.extend(_translate_lines(sec_lines_rot, float(sx0), float(sy0)))
        tracked.extend(_translate_lines(main_lines_rot, float(mx0), float(my0)))
        gt = sec_gt + "\n\n" + main_gt
    else:
        canvas.paste(main_rot, (mx0, my0))
        canvas.paste(sec_rot, (sx0, sy0))
        tracked.extend(_translate_lines(main_lines_rot, float(mx0), float(my0)))
        tracked.extend(_translate_lines(sec_lines_rot, float(sx0), float(sy0)))
        gt = main_gt + "\n\n" + sec_gt

    used_fams = tuple(dict.fromkeys([*fams1, *fams2]))
    return canvas, gt, tracked, used_fams


def _compose_mixed_orientation(
    catalog: FontCatalog,
    rng: random.Random,
    source_type: str,
    max_rec_chars: int = 64,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    styles = STYLES_BY_SOURCE[source_type]
    bg_rgb = rng.choice([(250, 250, 246), (246, 242, 232), (240, 244, 248)])
    main_doc = rng.choice([generate_paragraph_doc, generate_invoice_doc])(rng)
    sec_doc = generate_label_doc(rng)

    main_img, main_gt, main_lines, fams1 = _render_paper_doc(
        main_doc,
        catalog,
        rng,
        styles,
        max_width=700,
        paper_rgb=bg_rgb,
        allow_lines=False,
        max_rec_chars=max_rec_chars,
        min_body_size=21,
    )
    sec_img, sec_gt, sec_lines, fams2 = _render_paper_doc(
        sec_doc,
        catalog,
        rng,
        styles,
        max_width=420,
        paper_rgb=bg_rgb,
        allow_lines=False,
        max_rec_chars=max_rec_chars,
        min_body_size=21,
    )

    sheet, gt, tracked, fam_tup = _compose_two_panel_mixed(
        main_img, main_gt, main_lines, fams1, sec_img, sec_gt, sec_lines, fams2, bg_rgb, rng, pad=28, use_paper_bg=True
    )
    used_fams = list(fam_tup)
    if rng.random() < 0.4:
        stamp_spec = _pick_font_spec(catalog, rng, styles)
        stamp_font = _load_pil_font(stamp_spec, rng.randint(18, 22), rng=rng, prefer_bold=True)
        stamp_txt = adapt_text_to_font(generate_stamp_text(rng), stamp_spec, stamp_font).strip()
        if stamp_txt:
            stamp, stamp_lines = _render_stamp_image(stamp_txt, stamp_font, rng)
            stamp_rot, stamp_lines_rot = _rotate_img_and_lines(
                stamp, stamp_lines, _sample_arbitrary_angle(rng, 10.0), fill_rgb=(0, 0, 0, 0)
            )
            canvas_w, canvas_h = sheet.size
            max_sx = canvas_w - stamp_rot.width - 12
            max_sy = canvas_h - stamp_rot.height - 8
            if max_sx >= 12 and max_sy >= 8:
                occupied = [
                    (
                        int(math.floor(min(p[0] for p in ln.points))),
                        int(math.floor(min(p[1] for p in ln.points))),
                        int(math.ceil(max(p[0] for p in ln.points))),
                        int(math.ceil(max(p[1] for p in ln.points))),
                    )
                    for ln in tracked
                ]
                candidates: List[Tuple[int, int]] = [
                    (rng.randint(12, max_sx), rng.randint(8, max_sy)) for _ in range(48)
                ]
                for yf in (0.0, 0.25, 0.5, 0.75, 1.0):
                    for xf in (0.0, 0.25, 0.5, 0.75, 1.0):
                        candidates.append(
                            (
                                int(round(12 + xf * (max_sx - 12))),
                                int(round(8 + yf * (max_sy - 8))),
                            )
                        )
                placed_xy: Optional[Tuple[int, int]] = None
                for sx, sy in candidates:
                    cand_box = (sx, sy, sx + stamp_rot.width, sy + stamp_rot.height)
                    if not any(_boxes_overlap(cand_box, ob, pad=8) for ob in occupied):
                        placed_xy = (sx, sy)
                        break
                if placed_xy is not None:
                    sx, sy = placed_xy
                    sheet_rgba = sheet.convert("RGBA")
                    sheet_rgba.alpha_composite(stamp_rot, dest=(sx, sy))
                    sheet = sheet_rgba.convert("RGB")
                    tracked.extend(_translate_lines(stamp_lines_rot, float(sx), float(sy)))
                    gt = gt + "\n" + stamp_txt
                    used_fams.append(stamp_spec.family)

    return sheet, gt, tracked, tuple(dict.fromkeys(used_fams))


def _compose_game_mixed_scene(
    catalog: FontCatalog,
    rng: random.Random,
    styles: Sequence[str],
    max_rec_chars: int = 64,
) -> Tuple[Image.Image, str, List[TrackedLine], Tuple[str, ...]]:
    """Render one 3D game world containing two game HUD/quest cards at different orientations."""
    main_img, main_gt, main_lines, fams1 = _render_game_scene(
        catalog, rng, styles, desired_tilt_deg=rng.uniform(-14.0, 14.0), max_rec_chars=max_rec_chars
    )
    doc2 = generate_game_hud_doc(rng)
    sec_spec = _pick_font_spec(catalog, rng, styles)
    sec_size = rng.randint(19, 24)
    sec_font = _load_pil_font(sec_spec, sec_size, rng=rng, prefer_bold=True)
    sec_txt = adapt_text_to_font(doc2.lines[0], sec_spec, sec_font).strip() or "QUEST 01"
    pdraw = ImageDraw.Draw(Image.new("RGB", (400, 80)))
    wrapped = _wrap_text(pdraw, sec_txt, sec_font, 360)[:2]
    step = _measure_line_step(pdraw, sec_font, sec_size, pad=6)
    cw = min(420, max((pdraw.textbbox((0, 0), wln, font=sec_font)[2] for wln in wrapped), default=140) + 40)
    ch = len(wrapped) * step + 28
    card_bg = rng.choice([(18, 24, 38), (28, 20, 36), (18, 34, 30)])
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([(2, 2), (cw - 3, ch - 3)], radius=10, fill=(*card_bg, 232), outline=random_saturated_rgb(rng, min_v=0.6, max_v=0.95), width=2)
    card_lines: List[TrackedLine] = []
    cy = 14
    for wln in wrapped:
        _draw_tracked_line(card, cd, (18, cy), wln, sec_font, rng, card_lines, force_shadow=True, max_rec_chars=max_rec_chars)
        cy += step
    sec_rot, sec_lines_rot = _rotate_img_and_lines(
        card, card_lines, rng.choice([180.0, 90.0, 270.0, _sample_arbitrary_angle(rng, 22.0)]), fill_rgb=(0, 0, 0, 0)
    )
    pad = 20
    out_w = max(main_img.width, sec_rot.width + 40)
    out_h = main_img.height + sec_rot.height + pad
    world_ext = _render_3d_game_backdrop(out_w, out_h, rng, theme=rng.choice(["fantasy_gold", "scifi_cyan", "retro_dark"])).convert("RGBA")
    world_ext.paste(main_img.convert("RGBA"), (0, 0))
    sx = (out_w - sec_rot.width) // 2
    sy = main_img.height + pad // 2
    world_ext.alpha_composite(sec_rot, dest=(sx, sy))
    all_tracked = list(main_lines) + _translate_lines(sec_lines_rot, float(sx), float(sy))
    sec_gt = "\n".join(wrapped)
    return world_ext.convert("RGB"), f"{main_gt}\n\n{sec_gt}", all_tracked, tuple(dict.fromkeys([*fams1, sec_spec.family]))


def _randomize_pixel_resolution(
    img: Image.Image,
    lines: Sequence[TrackedLine],
    ground_truth: str,
    rng: random.Random,
) -> Tuple[Image.Image, List[TrackedLine]]:
    """Resize image targeting min_line_h_at_960 >= 13.5 (capping <= 1120 when small lines exist)."""
    w, h = img.size
    current_max = max(w, h)
    n_lines = max(1, ground_truth.count("\n") + 1)
    max_line_len = max((len(ln) for ln in ground_truth.splitlines()), default=20)
    min_line_h = min(
        (math.hypot(ln.points[3][0] - ln.points[0][0], ln.points[3][1] - ln.points[0][1]) for ln in lines),
        default=24.0,
    )

    if n_lines >= 7 or max_line_len >= 75:
        min_side = 700
    elif n_lines >= 4 or max_line_len >= 45:
        min_side = 560
    else:
        min_side = 380

    if 0.0 < min_line_h < 18.0:
        max_side = 1080
        min_side = max(min_side, min(max_side, 960))
    elif 0.0 < min_line_h < 22.0:
        max_side = 1120
    else:
        max_side = 1440

    if min_line_h > 1.0:
        min_for_small_text = int(math.ceil(current_max * (14.5 / min_line_h)))
        min_side = min(max_side, max(min_side, min_for_small_text))

    target_max = rng.randint(min(min_side, max_side), max_side)
    if abs(target_max - current_max) < 25:
        return img, list(lines)

    scale = target_max / float(current_max)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    sx = new_w / float(w)
    sy = new_h / float(h)
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    return img.resize((new_w, new_h), resample), _scale_lines(lines, sx, sy)


def _pick_bucket_angle(bucket: str, rng: random.Random) -> float:
    if bucket == "upright_0":
        return 0.0
    if bucket == "upside_down_180":
        return 180.0
    if bucket == "sideways_90_270":
        return rng.choice([90.0, 270.0])
    return _sample_arbitrary_angle(rng, min_abs_deg=6.0)


def _filter_scanlines_for_small_text(spec: NoiseSpec, lines: Sequence[TrackedLine]) -> NoiseSpec:
    """Keep crt_scanlines strictly on >14px text (min_line_h > 18px) so strokes are never chopped."""
    if "crt_scanlines" not in spec.applied_modifiers:
        return spec
    min_h = min(
        (math.hypot(ln.points[3][0] - ln.points[0][0], ln.points[3][1] - ln.points[0][1]) for ln in lines),
        default=24.0,
    )
    if min_h <= 18.0:
        mods = tuple(m for m in spec.applied_modifiers if m != "crt_scanlines")
        return NoiseSpec(spec.source_type, spec.intensity, mods)
    return spec


def render_sample(
    catalog: FontCatalog,
    rng: random.Random,
    orientation_bucket: str,
    source_type: str | None = None,
    forced_intensity: str | None = None,
    force_task: str | None = None,
    profile: str = "balanced",
    max_rec_len: int = 64,
) -> RenderedSample:
    """Render one synthetic OCR image with contrasting colors, 3D scenes, tracked quads, and random resolution."""
    if orientation_bucket not in ORIENTATION_BUCKETS:
        raise ValueError(f"Unknown orientation_bucket: {orientation_bucket}")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")

    if source_type is None:
        src_weights = SOURCE_WEIGHTS_BY_PROFILE[profile]
        source_type = rng.choices(list(src_weights.keys()), weights=list(src_weights.values()), k=1)[0]

    noise_spec = sample_noise_spec(source_type, rng, forced_intensity=forced_intensity, profile=profile)
    styles = STYLES_BY_SOURCE[source_type]

    def _apply_paper_pre_3d(sheet: Image.Image) -> Image.Image:
        if noise_spec.intensity == "pristine":
            return sheet
        s = 0.55 if noise_spec.intensity == "light" else (0.78 if noise_spec.intensity == "medium" else 0.92)
        if "backside_bleedthrough" in noise_spec.applied_modifiers:
            sheet = mod_backside_bleedthrough(sheet, rng, s)
        if "ink_fade_streaks" in noise_spec.applied_modifiers:
            sheet = mod_ink_fade_streaks(sheet, rng, s)
        if "crumple_folds" in noise_spec.applied_modifiers:
            sheet = mod_crumple_folds(sheet, rng, s)
        return sheet

    def _dark_room_bg(rw: int, rh: int, r: random.Random) -> Tuple[Image.Image, RGB]:
        room_col = r.choice([(20, 22, 28), (28, 30, 36), (36, 32, 30)])
        return Image.new("RGB", (rw, rh), room_col), room_col

    if orientation_bucket == "mixed_orientation":
        angle = -1.0
        task = "text"
        if source_type == "game_3d_shapes":
            img, gt, tracked, fams = _render_game_3d_shapes_scene(
                catalog, rng, styles, allow_tilted_tags=True, max_rec_chars=max_rec_len
            )
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type in ("clean_scan_doc", "phone_photo_paper"):
            img, gt, tracked, fams = _compose_mixed_orientation(
                catalog, rng, source_type, max_rec_chars=max_rec_len
            )
            img = _apply_paper_pre_3d(img)
            rem = tuple(m for m in noise_spec.applied_modifiers if m not in ("crumple_folds", "backside_bleedthrough", "ink_fade_streaks"))
            if source_type == "phone_photo_paper":
                yaw = rng.uniform(-22.0, 22.0) if noise_spec.intensity != "pristine" else rng.uniform(-8.0, 8.0)
                pitch = rng.uniform(-24.0, 24.0) if noise_spec.intensity != "pristine" else rng.uniform(-8.0, 8.0)
                img, tracked = _project_object_onto_3d_backdrop(
                    img, tracked, make_desk_surface, rng, roll_deg=0.0, yaw_deg=yaw, pitch_deg=pitch, margin_px=34
                )
            eff_spec = _filter_scanlines_for_small_text(NoiseSpec(source_type, noise_spec.intensity, rem), tracked)
            applied_mods = _filter_scanlines_for_small_text(noise_spec, tracked).applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type == "receipt_thermal_label":
            r1_img, r1_gt, r1_lines, f1 = _render_receipt_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, min_font_size=20, compact=True
            )
            r2_img, r2_gt, r2_lines, f2 = _render_receipt_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, min_font_size=20, compact=True
            )
            r1_img = _apply_paper_pre_3d(r1_img)
            r2_img = _apply_paper_pre_3d(r2_img)
            sheet, gt, tracked, fams = _compose_two_panel_mixed(
                r1_img, r1_gt, r1_lines, f1, r2_img, r2_gt, r2_lines, f2, _sample_corner_rgb(r1_img), rng, pad=20, use_paper_bg=False
            )
            yaw = rng.uniform(-20.0, 20.0) if noise_spec.intensity != "pristine" else rng.uniform(-8.0, 8.0)
            pitch = rng.uniform(-22.0, 22.0) if noise_spec.intensity != "pristine" else rng.uniform(-8.0, 8.0)
            img, tracked = _project_object_onto_3d_backdrop(
                sheet, tracked, make_desk_surface, rng, roll_deg=0.0, yaw_deg=yaw, pitch_deg=pitch, margin_px=32
            )
            rem = tuple(m for m in noise_spec.applied_modifiers if m not in ("crumple_folds", "backside_bleedthrough", "ink_fade_streaks"))
            eff_spec = _filter_scanlines_for_small_text(NoiseSpec(source_type, noise_spec.intensity, rem), tracked)
            applied_mods = _filter_scanlines_for_small_text(noise_spec, tracked).applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type == "web_ui_screenshot":
            w1_img, t1, w1_gt, w1_lines, f1 = _render_web_ui_scene(
                catalog, rng, styles, force_task="text", max_rec_chars=max_rec_len, compact=True
            )
            w2_img, w2_gt, w2_lines, f2 = _render_table_card(
                generate_table_doc(rng),
                catalog,
                rng,
                styles,
                dark_mode=(sum(_sample_corner_rgb(w1_img)) < 320),
                max_rec_chars=max_rec_len,
                min_font_size=21,
                compact=True,
            )
            task = t1
            img, gt, tracked, fams = _compose_two_panel_mixed(
                w1_img, w1_gt, w1_lines, f1, w2_img, w2_gt, w2_lines, f2, _sample_corner_rgb(w1_img), rng, pad=20
            )
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type == "terminal_ide_screenshot":
            shared_dark = rng.random() < 0.68
            t1_img, t1_gt, t1_lines, f1 = _render_terminal_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, compact=True, dark_mode=shared_dark
            )
            t2_img, t2_gt, t2_lines, f2 = _render_terminal_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, compact=True, dark_mode=shared_dark
            )
            img, gt, tracked, fams = _compose_two_panel_mixed(
                t1_img, t1_gt, t1_lines, f1, t2_img, t2_gt, t2_lines, f2, _sample_corner_rgb(t1_img), rng, pad=20
            )
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type == "messenger_social_card":
            shared_dark = rng.random() < 0.48
            m1_img, m1_gt, m1_lines, f1 = _render_messenger_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, compact=True, dark_mode=shared_dark
            )
            m2_img, m2_gt, m2_lines, f2 = _render_messenger_scene(
                catalog, rng, styles, max_rec_chars=max_rec_len, compact=True, dark_mode=shared_dark
            )
            img, gt, tracked, fams = _compose_two_panel_mixed(
                m1_img, m1_gt, m1_lines, f1, m2_img, m2_gt, m2_lines, f2, _sample_corner_rgb(m1_img), rng, pad=20
            )
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)
        elif source_type == "phone_photo_screen":
            s1_img, task, s1_gt, s1_lines, f1 = _render_web_ui_scene(
                catalog, rng, styles, force_task="text", max_rec_chars=max_rec_len, compact=True
            )
            s2_img, s2_gt, s2_lines, f2 = _render_table_card(
                generate_table_doc(rng),
                catalog,
                rng,
                styles,
                dark_mode=(sum(_sample_corner_rgb(s1_img)) < 320),
                max_rec_chars=max_rec_len,
                min_font_size=21,
                compact=True,
            )
            inner, gt, tracked, fams = _compose_two_panel_mixed(
                s1_img, s1_gt, s1_lines, f1, s2_img, s2_gt, s2_lines, f2, _sample_corner_rgb(s1_img), rng, pad=18
            )
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            pre_scale = 0.5 if eff_spec.intensity == "light" else (0.75 if eff_spec.intensity == "medium" else 0.90)
            if eff_spec.intensity != "pristine":
                if "moire_screen_grid" in eff_spec.applied_modifiers:
                    inner = mod_moire_screen_grid(inner, rng, pre_scale)
                if "crt_scanlines" in eff_spec.applied_modifiers:
                    inner = mod_crt_scanlines(inner, rng, pre_scale)
            pad = rng.randint(12, 20)
            bezel = Image.new("RGB", (inner.width + pad * 2, inner.height + pad * 2 + 10), rng.choice([(18, 19, 23), (30, 32, 38)]))
            bezel.paste(inner, (pad, pad))
            tracked = _translate_lines(tracked, float(pad), float(pad))
            yaw = rng.uniform(-16.0, 16.0) if eff_spec.intensity != "pristine" else rng.uniform(-8.0, 8.0)
            pitch = rng.uniform(-14.0, 14.0) if eff_spec.intensity != "pristine" else rng.uniform(-6.0, 6.0)
            img, tracked = _project_object_onto_3d_backdrop(
                bezel, tracked, _dark_room_bg, rng, roll_deg=0.0, yaw_deg=yaw, pitch_deg=pitch, margin_px=20
            )
            rem = tuple(m for m in eff_spec.applied_modifiers if m not in ("moire_screen_grid", "crt_scanlines"))
            img = apply_noise_spec(img, NoiseSpec(source_type, eff_spec.intensity, rem), rng)
        else:  # game_screenshot
            img, gt, tracked, fams = _compose_game_mixed_scene(catalog, rng, styles, max_rec_chars=max_rec_len)
            eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
            applied_mods = eff_spec.applied_modifiers
            img = apply_noise_spec(img, eff_spec, rng)

    elif source_type in ("phone_photo_paper", "receipt_thermal_label"):
        if source_type == "receipt_thermal_label":
            task = "text"
            sheet, gt, tracked, fams = _render_receipt_scene(catalog, rng, styles, max_rec_chars=max_rec_len)
        else:
            task = force_task or ("table" if rng.random() < 0.25 else "text")
            if task == "table":
                sheet, gt, tracked, fams = _render_table_card(
                    generate_table_doc(rng), catalog, rng, styles, dark_mode=False, max_rec_chars=max_rec_len
                )
            else:
                doc = rng.choice([generate_paragraph_doc, generate_invoice_doc, generate_label_doc])(rng)
                sheet, gt, tracked, fams = _render_paper_doc(
                    doc, catalog, rng, styles, max_width=rng.randint(940, 1180), max_rec_chars=max_rec_len
                )

        sheet = _apply_paper_pre_3d(sheet)
        angle = _pick_bucket_angle(orientation_bucket, rng)
        yaw = rng.uniform(-24.0, 24.0) if noise_spec.intensity != "pristine" else rng.uniform(-10.0, 10.0)
        pitch = rng.uniform(-28.0, 28.0) if noise_spec.intensity != "pristine" else rng.uniform(-10.0, 10.0)
        img, tracked = _project_object_onto_3d_backdrop(
            sheet, tracked, make_desk_surface, rng, roll_deg=angle, yaw_deg=yaw, pitch_deg=pitch
        )
        rem = tuple(m for m in noise_spec.applied_modifiers if m not in ("crumple_folds", "backside_bleedthrough", "ink_fade_streaks"))
        eff_spec = _filter_scanlines_for_small_text(NoiseSpec(source_type, noise_spec.intensity, rem), tracked)
        applied_mods = _filter_scanlines_for_small_text(noise_spec, tracked).applied_modifiers
        img = apply_noise_spec(img, eff_spec, rng)

    elif source_type == "phone_photo_screen":
        if force_task == "table" or (force_task is None and rng.random() < 0.22):
            inner, gt, tracked, fams = _render_table_card(
                generate_table_doc(rng), catalog, rng, styles, dark_mode=(rng.random() < 0.5), max_rec_chars=max_rec_len
            )
            task = "table"
        else:
            inner, task, gt, tracked, fams = _render_web_ui_scene(
                catalog, rng, styles, force_task="text", max_rec_chars=max_rec_len
            )

        eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
        applied_mods = eff_spec.applied_modifiers
        pre_scale = 0.5 if eff_spec.intensity == "light" else (0.75 if eff_spec.intensity == "medium" else 0.90)
        if eff_spec.intensity != "pristine":
            if "moire_screen_grid" in eff_spec.applied_modifiers:
                inner = mod_moire_screen_grid(inner, rng, pre_scale)
            if "crt_scanlines" in eff_spec.applied_modifiers:
                inner = mod_crt_scanlines(inner, rng, pre_scale)

        pad = rng.randint(20, 34)
        bezel = Image.new("RGB", (inner.width + pad * 2, inner.height + pad * 2 + 12), rng.choice([(18, 19, 23), (30, 32, 38)]))
        bezel.paste(inner, (pad, pad))
        bd = ImageDraw.Draw(bezel)
        bd.ellipse([(bezel.width - 28, bezel.height - 10), (bezel.width - 22, bezel.height - 4)], fill=(70, 210, 120))
        tracked = _translate_lines(tracked, float(pad), float(pad))

        angle = _pick_bucket_angle(orientation_bucket, rng)
        yaw = rng.uniform(-26.0, 26.0) if eff_spec.intensity != "pristine" else rng.uniform(-12.0, 12.0)
        pitch = rng.uniform(-22.0, 22.0) if eff_spec.intensity != "pristine" else rng.uniform(-10.0, 10.0)

        img, tracked = _project_object_onto_3d_backdrop(
            bezel, tracked, _dark_room_bg, rng, roll_deg=angle, yaw_deg=yaw, pitch_deg=pitch, margin_px=34
        )
        rem = tuple(m for m in eff_spec.applied_modifiers if m not in ("moire_screen_grid", "crt_scanlines"))
        img = apply_noise_spec(img, NoiseSpec(source_type, eff_spec.intensity, rem), rng)

    elif source_type == "game_screenshot":
        task = "text"
        angle = _pick_bucket_angle(orientation_bucket, rng)
        if orientation_bucket == "arbitrary_angle":
            img, gt, tracked, fams = _render_game_scene(
                catalog, rng, styles, desired_tilt_deg=angle, max_rec_chars=max_rec_len
            )
        else:
            img, gt, tracked, fams = _render_game_scene(
                catalog, rng, styles, desired_tilt_deg=None, max_rec_chars=max_rec_len
            )
            if abs(angle) >= 0.2:
                img, tracked = _rotate_img_and_lines(
                    img, tracked, angle, fill_rgb=_sample_corner_rgb(img), border_mode="constant"
                )
        eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
        applied_mods = eff_spec.applied_modifiers
        img = apply_noise_spec(img, eff_spec, rng)

    elif source_type == "game_3d_shapes":
        task = "text"
        angle = _pick_bucket_angle(orientation_bucket, rng)
        img, gt, tracked, fams = _render_game_3d_shapes_scene(
            catalog, rng, styles, allow_tilted_tags=True, max_rec_chars=max_rec_len, tilt_deg=angle
        )
        eff_spec = _filter_scanlines_for_small_text(noise_spec, tracked)
        applied_mods = eff_spec.applied_modifiers
        img = apply_noise_spec(img, eff_spec, rng)

    else:
        if source_type == "clean_scan_doc":
            task = force_task or ("table" if rng.random() < 0.25 else "text")
            if task == "table":
                img, gt, tracked, fams = _render_table_card(
                    generate_table_doc(rng), catalog, rng, styles, dark_mode=False, max_rec_chars=max_rec_len
                )
            else:
                doc = rng.choice([generate_paragraph_doc, generate_invoice_doc, generate_label_doc])(rng)
                img, gt, tracked, fams = _render_paper_doc(
                    doc, catalog, rng, styles, max_width=rng.randint(940, 1180), max_rec_chars=max_rec_len
                )
            img = _apply_paper_pre_3d(img)
            rem = tuple(m for m in noise_spec.applied_modifiers if m not in ("crumple_folds", "backside_bleedthrough", "ink_fade_streaks"))
            eff_spec = NoiseSpec(source_type, noise_spec.intensity, rem)
        elif source_type == "web_ui_screenshot":
            img, task, gt, tracked, fams = _render_web_ui_scene(
                catalog, rng, styles, force_task=force_task, max_rec_chars=max_rec_len
            )
            eff_spec = noise_spec
        elif source_type == "terminal_ide_screenshot":
            task = "text"
            img, gt, tracked, fams = _render_terminal_scene(catalog, rng, styles, max_rec_chars=max_rec_len)
            eff_spec = noise_spec
        else:  # messenger_social_card
            task = "text"
            img, gt, tracked, fams = _render_messenger_scene(catalog, rng, styles, max_rec_chars=max_rec_len)
            eff_spec = noise_spec

        eff_spec = _filter_scanlines_for_small_text(eff_spec, tracked)
        applied_mods = _filter_scanlines_for_small_text(noise_spec, tracked).applied_modifiers
        angle = _pick_bucket_angle(orientation_bucket, rng)
        if abs(angle) >= 0.2:
            img, tracked = _rotate_img_and_lines(img, tracked, angle, fill_rgb=_sample_corner_rgb(img))
        img = apply_noise_spec(img, eff_spec, rng)

    img, tracked = _randomize_pixel_resolution(img, tracked, gt, rng)
    final_lines = _filter_and_clamp_lines(tracked, img.width, img.height)
    prompt = "Table Recognition:" if task == "table" else "Text Recognition:"
    return RenderedSample(
        image=img,
        task=task,
        prompt=prompt,
        ground_truth=gt,
        orientation_bucket=orientation_bucket,
        angle_deg=angle,
        source_type=source_type,
        noise_intensity=noise_spec.intensity,
        noise_modifiers=applied_mods,
        font_families=fams,
        lines=tuple(final_lines),
    )
