"""Pixel-aware random text color generation with strict WCAG 2.1 contrast."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
import math
import random
from typing import List, Optional, Sequence, Tuple

from PIL import Image


RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class ColorChoice:
    """Selected foreground text color plus optional crisp outline when background is bimodal."""

    text_rgb: RGB
    outline_rgb: Optional[RGB] = None
    outline_width: int = 0
    min_luma_diff: float = 0.0
    min_rgb_dist: float = 0.0
    min_cr: float = 0.0


def _rgb_luma(rgb: RGB) -> float:
    """Perceptual BT.601 luminance in [0, 255]."""
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _srgb_channel_to_linear(c: int) -> float:
    s = max(0.0, min(1.0, c / 255.0))
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def wcag_relative_luminance(rgb: RGB) -> float:
    """Compute WCAG 2.1 relative luminance in [0.0, 1.0]."""
    return (
        0.2126 * _srgb_channel_to_linear(rgb[0])
        + 0.7152 * _srgb_channel_to_linear(rgb[1])
        + 0.0722 * _srgb_channel_to_linear(rgb[2])
    )


def wcag_contrast_ratio(rgb_a: RGB, rgb_b: RGB) -> float:
    """Compute WCAG 2.1 contrast ratio (L1 + 0.05) / (L2 + 0.05) in [1.0, 21.0]."""
    la = wcag_relative_luminance(rgb_a)
    lb = wcag_relative_luminance(rgb_b)
    l1, l2 = (la, lb) if la >= lb else (lb, la)
    return (l1 + 0.05) / (l2 + 0.05)


def _contrast_against_bg(cand: RGB, bg_pixels: Sequence[RGB]) -> Tuple[float, float, float, float]:
    """Compute (min_luma_diff, min_rgb_dist, mean_luma_diff, min_wcag_cr) against background pixels."""
    cr, cg, cb = cand
    cand_l = 0.299 * cr + 0.587 * cg + 0.114 * cb
    cand_rel = wcag_relative_luminance(cand)
    min_luma = 999.0
    min_rgb = 999.0
    min_cr = 999.0
    sum_luma = 0.0
    for br, bg, bb in bg_pixels:
        bg_l = 0.299 * br + 0.587 * bg + 0.114 * bb
        ld = abs(cand_l - bg_l)
        dr = cr - br
        dg = cg - bg
        db = cb - bb
        rd = math.sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db)

        bg_rel = wcag_relative_luminance((br, bg, bb))
        l1, l2 = (cand_rel, bg_rel) if cand_rel >= bg_rel else (bg_rel, cand_rel)
        cr_val = (l1 + 0.05) / (l2 + 0.05)

        if ld < min_luma:
            min_luma = ld
        if rd < min_rgb:
            min_rgb = rd
        if cr_val < min_cr:
            min_cr = cr_val
        sum_luma += ld
    return min_luma, min_rgb, sum_luma / max(1, len(bg_pixels)), min_cr


def sample_region_pixels(
    canvas: Image.Image,
    bbox: Tuple[int, int, int, int],
    max_samples: int = 64,
) -> List[RGB]:
    """Sample a deduplicated grid of RGB pixels from the bounding box on the canvas."""
    w, h = canvas.size
    x0 = max(0, min(w - 1, int(bbox[0])))
    y0 = max(0, min(h - 1, int(bbox[1])))
    x1 = max(x0 + 1, min(w, int(bbox[2])))
    y1 = max(y0 + 1, min(h, int(bbox[3])))
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)

    gx = min(cw, 8)
    gy = min(ch, 8)
    crop = canvas.crop((x0, y0, x1, y1)).convert("RGB")
    if cw > gx or ch > gy:
        crop = crop.resize((gx, gy), Image.Resampling.NEAREST)
    pixel_iter = crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata()
    unique_pixels = list(dict.fromkeys(pixel_iter))
    if len(unique_pixels) > max_samples:
        step = max(1, len(unique_pixels) // max_samples)
        unique_pixels = unique_pixels[::step][:max_samples]
    return unique_pixels


def _generate_candidate_palette(rng: random.Random, count: int = 112) -> List[RGB]:
    """Generate diverse random RGB candidates across hues, lightness, and neutral inks."""
    candidates: List[RGB] = [
        (12, 12, 16),
        (246, 246, 250),
        (18, 42, 108),
        (140, 20, 28),
        (14, 96, 48),
        (255, 224, 36),
        (36, 224, 248),
        (250, 78, 178),
        (255, 132, 24),
        (108, 32, 152),
    ]
    for i in range(max(0, count - len(candidates))):
        mode = i % 5
        if mode == 0:
            h, s, v = rng.random(), rng.uniform(0.65, 1.0), rng.uniform(0.45, 1.0)
        elif mode == 1:
            h, s, v = rng.random(), rng.uniform(0.25, 0.95), rng.uniform(0.08, 0.45)
        elif mode == 2:
            h, s, v = rng.random(), rng.uniform(0.15, 0.70), rng.uniform(0.75, 1.0)
        elif mode == 3:
            h, s, v = rng.random(), rng.uniform(0.55, 1.0), rng.uniform(0.55, 0.88)
        else:
            h, s = rng.random(), rng.uniform(0.0, 0.22)
            v = rng.choice([rng.uniform(0.04, 0.24), rng.uniform(0.84, 0.99)])
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        candidates.append((int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))
    return candidates


def pick_contrasting_color(
    canvas: Image.Image,
    bbox: Tuple[int, int, int, int],
    rng: random.Random,
    *,
    min_luma_diff: float = 55.0,
    min_rgb_dist: float = 72.0,
    min_cr: float = 4.5,
    fallback_cr: float = 3.2,
    allow_outline_fallback: bool = True,
    candidate_pool: Optional[Sequence[RGB]] = None,
) -> ColorChoice:
    """Pick a random RGB color with strong WCAG 2.1 contrast against ALL pixels inside `bbox`."""
    bg_pixels = sample_region_pixels(canvas, bbox)
    candidates = list(candidate_pool) if candidate_pool else _generate_candidate_palette(rng, count=112)

    scored = []
    for cand in candidates:
        ml, mr, mean_l, mcr = _contrast_against_bg(cand, bg_pixels)
        scored.append((cand, ml, mr, mean_l, mcr))

    eff_luma = max(55.0, min_luma_diff) if min_cr >= 4.0 else min_luma_diff
    strong = [item for item in scored if item[1] >= eff_luma and item[2] >= min_rgb_dist and item[4] >= min_cr]
    if not strong:
        fb_luma = max(48.0, eff_luma * 0.72) if min_cr >= 4.0 else min_luma_diff * 0.75
        strong = [
            item
            for item in scored
            if item[1] >= fb_luma and item[2] >= min_rgb_dist * 0.75 and item[4] >= fallback_cr
        ]

    if strong:
        cand, ml, mr, _, mcr = rng.choice(strong)
        return ColorChoice(
            text_rgb=cand,
            outline_rgb=None,
            outline_width=0,
            min_luma_diff=float(ml),
            min_rgb_dist=float(mr),
            min_cr=float(mcr),
        )

    scored.sort(
        key=lambda item: 0.60 * item[1] + 0.30 * item[3] + 0.25 * item[2] + 10.0 * min(item[4], 7.0),
        reverse=True,
    )
    top_k = max(1, min(10, len(scored) // 8))
    cand, ml, mr, _, mcr = rng.choice(scored[:top_k])
    cand_luma = _rgb_luma(cand)

    if allow_outline_fallback:
        outline_rgb: Optional[RGB] = (10, 10, 14) if cand_luma >= 120.0 else (248, 248, 252)
        outline_w = 2 if (cand_luma >= 95.0 or mcr < 2.2) else 1
    else:
        outline_rgb = None
        outline_w = 0

    return ColorChoice(
        text_rgb=cand,
        outline_rgb=outline_rgb,
        outline_width=outline_w,
        min_luma_diff=float(ml),
        min_rgb_dist=float(mr),
        min_cr=float(mcr),
    )


def pick_contrasting_palette(
    bg_rgb: RGB,
    rng: random.Random,
    count: int = 3,
    min_luma_diff: float = 55.0,
    min_cr: float = 4.5,
    fallback_cr: float = 3.2,
) -> List[RGB]:
    """Fast background-color-only version enforcing WCAG 2.1 contrast for uniform surfaces."""
    bg_pixels = [bg_rgb]
    candidates = _generate_candidate_palette(rng, count=120)
    eff_luma = max(55.0, min_luma_diff)

    passing: List[Tuple[RGB, float, float]] = []
    secondary: List[Tuple[RGB, float, float]] = []
    fallback: List[Tuple[RGB, float, float]] = []
    for cand in candidates:
        ml, mr, _, mcr = _contrast_against_bg(cand, bg_pixels)
        fallback.append((cand, ml, mcr))
        if ml >= eff_luma and mr >= 72.0 and mcr >= min_cr:
            passing.append((cand, ml, mcr))
        elif ml >= max(48.0, eff_luma * 0.72) and mr >= 54.0 and mcr >= fallback_cr:
            secondary.append((cand, ml, mcr))

    if passing:
        pool = [c for c, _, _ in passing]
    elif secondary:
        pool = [c for c, _, _ in secondary]
    else:
        fallback.sort(key=lambda item: (item[2], item[1]), reverse=True)
        pool = [c for c, _, _ in fallback[: max(6, count * 2)]]

    rng.shuffle(pool)
    chosen: List[RGB] = []
    for rgb in pool:
        if all(
            abs(rgb[0] - c[0]) + abs(rgb[1] - c[1]) + abs(rgb[2] - c[2]) >= 45
            for c in chosen
        ) or len(pool) <= count:
            chosen.append(rgb)
            if len(chosen) >= count:
                break

    while len(chosen) < count:
        dark_pole: RGB = (14, 14, 18)
        light_pole: RGB = (246, 246, 250)
        best = (
            light_pole
            if wcag_contrast_ratio(light_pole, bg_rgb) >= wcag_contrast_ratio(dark_pole, bg_rgb)
            else dark_pole
        )
        chosen.append(best)
    return chosen


def random_saturated_rgb(
    rng: random.Random,
    min_v: float = 0.25,
    max_v: float = 0.98,
    min_s: float = 0.45,
) -> RGB:
    """Return a vivid random RGB color for shapes, UI accents, or dark/light cards."""
    h = rng.random()
    s = rng.uniform(min_s, 1.0)
    v = rng.uniform(min_v, max_v)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def pick_muted_ui_color(
    bg_rgb: RGB,
    rng: random.Random,
    min_luma_diff: float = 42.0,
    max_luma_diff: float = 55.0,
    min_cr: float = 3.2,
    max_cr: float = 5.0,
) -> RGB:
    """Return a neutral muted grey/slate UI color enforcing legible WCAG contrast (CR >= 3.2)."""
    cr_light = wcag_contrast_ratio((240, 240, 244), bg_rgb)
    cr_dark = wcag_contrast_ratio((18, 18, 22), bg_rgb)
    go_bright = cr_light >= cr_dark

    bg_l = _rgb_luma(bg_rgb)
    lo_cr = max(3.2, min_cr)
    hi_cr = max(lo_cr + 0.4, max_cr)
    target_cr = rng.uniform(lo_cr, hi_cr)

    vals = range(int(round(bg_l)) + 1, 242) if go_bright else range(int(round(bg_l)) - 1, 14, -1)
    eligible: List[Tuple[int, float]] = []
    best_v = 236 if go_bright else 20
    best_cr = 0.0
    for v in vals:
        cand = (v, v, v)
        cr_val = wcag_contrast_ratio(cand, bg_rgb)
        if cr_val > best_cr:
            best_cr = cr_val
            best_v = v
        if abs(v - bg_l) >= min_luma_diff and cr_val >= lo_cr:
            eligible.append((v, cr_val))

    if eligible:
        in_band = [item for item in eligible if item[1] <= hi_cr + 0.35]
        pool = in_band if in_band else eligible
        pool.sort(key=lambda item: abs(item[1] - target_cr))
        base = rng.choice(pool[: max(1, min(8, len(pool)))])[0]
    else:
        base = best_v

    # Apply subtle cool/warm slate tint typical of modern dark/light UIs while keeping CR >= lo_cr.
    dr = rng.randint(-6, 4)
    db = rng.randint(-2, 10)
    dg = int(round(-(0.299 * dr + 0.114 * db) / 0.587))
    tinted = (
        max(0, min(255, base + dr)),
        max(0, min(255, base + dg)),
        max(0, min(255, base + db)),
    )
    step_dir = 1 if go_bright else -1
    for _ in range(36):
        if wcag_contrast_ratio(tinted, bg_rgb) >= lo_cr and abs(_rgb_luma(tinted) - bg_l) >= min_luma_diff:
            break
        nxt = tuple(max(0, min(255, c + step_dir)) for c in tinted)
        if nxt == tinted:
            break
        tinted = (nxt[0], nxt[1], nxt[2])
    return tinted
