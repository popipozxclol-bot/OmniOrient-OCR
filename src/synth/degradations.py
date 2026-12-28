"""Scene-aware pure-Pillow + vectorized-NumPy 3D camera projection and calibrated physical degradations."""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps


Point2D = Tuple[float, float]


@dataclass(frozen=True)
class NoiseSpec:
    """Sampling specification for a scene's noise modifiers."""

    source_type: str
    intensity: str  # "pristine", "light", "medium", "heavy_combo"
    applied_modifiers: Tuple[str, ...]


PROFILES: Tuple[str, ...] = ("balanced", "v2_ui_clean", "uniform")

# Higher heavy_combo & medium share while keeping clean/light examples non-rare.
INTENSITY_WEIGHTS_BY_SOURCE: Dict[str, Dict[str, float]] = {
    "web_ui_screenshot": {"pristine": 0.28, "light": 0.32, "medium": 0.25, "heavy_combo": 0.15},
    "terminal_ide_screenshot": {"pristine": 0.30, "light": 0.30, "medium": 0.25, "heavy_combo": 0.15},
    "game_screenshot": {"pristine": 0.22, "light": 0.28, "medium": 0.28, "heavy_combo": 0.22},
    "game_3d_shapes": {"pristine": 0.20, "light": 0.30, "medium": 0.28, "heavy_combo": 0.22},
    "messenger_social_card": {"pristine": 0.25, "light": 0.30, "medium": 0.25, "heavy_combo": 0.20},
    "clean_scan_doc": {"pristine": 0.18, "light": 0.27, "medium": 0.30, "heavy_combo": 0.25},
    "phone_photo_screen": {"pristine": 0.08, "light": 0.22, "medium": 0.35, "heavy_combo": 0.35},
    "phone_photo_paper": {"pristine": 0.08, "light": 0.22, "medium": 0.35, "heavy_combo": 0.35},
    "receipt_thermal_label": {"pristine": 0.08, "light": 0.22, "medium": 0.35, "heavy_combo": 0.35},
}

# v2_ui_clean: ~70% pristine+light, ~23% medium, ~7% heavy_combo across UI/clean weighted sources.
INTENSITY_WEIGHTS_V2_UI_CLEAN: Dict[str, Dict[str, float]] = {
    "web_ui_screenshot": {"pristine": 0.44, "light": 0.34, "medium": 0.17, "heavy_combo": 0.05},
    "terminal_ide_screenshot": {"pristine": 0.46, "light": 0.34, "medium": 0.15, "heavy_combo": 0.05},
    "messenger_social_card": {"pristine": 0.40, "light": 0.35, "medium": 0.19, "heavy_combo": 0.06},
    "clean_scan_doc": {"pristine": 0.34, "light": 0.36, "medium": 0.23, "heavy_combo": 0.07},
    "game_screenshot": {"pristine": 0.32, "light": 0.34, "medium": 0.26, "heavy_combo": 0.08},
    "game_3d_shapes": {"pristine": 0.30, "light": 0.35, "medium": 0.27, "heavy_combo": 0.08},
    "phone_photo_screen": {"pristine": 0.22, "light": 0.34, "medium": 0.33, "heavy_combo": 0.11},
    "phone_photo_paper": {"pristine": 0.20, "light": 0.35, "medium": 0.33, "heavy_combo": 0.12},
    "receipt_thermal_label": {"pristine": 0.22, "light": 0.34, "medium": 0.32, "heavy_combo": 0.12},
}

INTENSITY_WEIGHTS_UNIFORM: Dict[str, Dict[str, float]] = {
    src: {"pristine": 0.25, "light": 0.25, "medium": 0.25, "heavy_combo": 0.25}
    for src in (
        "web_ui_screenshot",
        "terminal_ide_screenshot",
        "messenger_social_card",
        "clean_scan_doc",
        "game_screenshot",
        "game_3d_shapes",
        "phone_photo_screen",
        "phone_photo_paper",
        "receipt_thermal_label",
    )
}

INTENSITY_WEIGHTS_BY_PROFILE: Dict[str, Dict[str, Dict[str, float]]] = {
    "balanced": INTENSITY_WEIGHTS_BY_SOURCE,
    "v2_ui_clean": INTENSITY_WEIGHTS_V2_UI_CLEAN,
    "uniform": INTENSITY_WEIGHTS_UNIFORM,
}

# Digital screenshot pools exclude optical camera artifacts (lens_vignette / defocus_blur)
# and include subpixel ClearType / YUV 4:2:0 effects instead.
MODIFIER_POOL_BY_SOURCE: Dict[str, List[str]] = {
    "clean_scan_doc": [
        "backside_bleedthrough",
        "ink_fade_streaks",
        "shadow_cast",
        "defocus_blur",
        "sensor_noise",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "phone_photo_paper": [
        "crumple_folds",
        "backside_bleedthrough",
        "shadow_cast",
        "glare_flash",
        "depth_of_field",
        "lens_vignette",
        "chromatic_aberration",
        "defocus_blur",
        "motion_blur",
        "sensor_noise",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "phone_photo_screen": [
        "moire_screen_grid",
        "crt_scanlines",
        "subpixel_cleartype",
        "glare_flash",
        "shadow_cast",
        "depth_of_field",
        "lens_vignette",
        "chromatic_aberration",
        "defocus_blur",
        "sensor_noise",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "game_screenshot": [
        "crt_scanlines",
        "subpixel_cleartype",
        "chromatic_aberration",
        "glare_flash",
        "color_shift_contrast",
        "downscale_upscale",
        "jpeg_recompress",
    ],
    "game_3d_shapes": [
        "crt_scanlines",
        "chromatic_aberration",
        "lens_vignette",
        "glare_flash",
        "defocus_blur",
        "motion_blur",
        "color_shift_contrast",
        "downscale_upscale",
        "jpeg_recompress",
    ],
    "web_ui_screenshot": [
        "subpixel_cleartype",
        "downscale_upscale",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "terminal_ide_screenshot": [
        "subpixel_cleartype",
        "downscale_upscale",
        "chromatic_aberration",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "receipt_thermal_label": [
        "ink_fade_streaks",
        "crumple_folds",
        "shadow_cast",
        "glare_flash",
        "depth_of_field",
        "lens_vignette",
        "defocus_blur",
        "sensor_noise",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
    "messenger_social_card": [
        "subpixel_cleartype",
        "downscale_upscale",
        "color_shift_contrast",
        "jpeg_recompress",
    ],
}

_MUTUALLY_EXCLUSIVE_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("defocus_blur", "motion_blur", "downscale_upscale"),
    ("glare_flash", "ink_fade_streaks"),
    ("moire_screen_grid", "crt_scanlines"),
)


def _solve_linear_system(matrix: List[List[float]], rhs: List[float]) -> List[float]:
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            raise ValueError("Singular perspective matrix")
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def find_perspective_coeffs(src_pts: Sequence[Point2D], dst_pts: Sequence[Point2D]) -> Tuple[float, ...]:
    matrix: List[List[float]] = []
    rhs: List[float] = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    return tuple(_solve_linear_system(matrix, rhs))


def project_3d_plane_with_points(
    img: Image.Image,
    points: Sequence[Point2D],
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    fov_deg: float = 48.0,
    fill_rgb: Tuple[int, int, int] | Tuple[int, int, int, int] = (20, 20, 24),
    expand: bool = True,
    border_mode: str = "constant",
) -> Tuple[Image.Image, List[Point2D]]:
    """Apply true 3D camera rotation + pinhole projection and transform all 2D points identically."""
    w, h = img.size
    if abs(yaw_deg) < 0.2 and abs(pitch_deg) < 0.2 and abs(roll_deg) < 0.2:
        return img, [(float(x), float(y)) for (x, y) in points]

    rx, ry, rz = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    # Rotation matrix R = Rz * Ry * Rx
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r20 = -sy
    r21 = cy * sx

    focal = (max(w, h) * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    cam_dist = focal * 1.45
    half_w, half_h = w * 0.5, h * 0.5

    def _project_pt(px: float, py: float) -> Point2D:
        x0 = px - half_w
        y0 = py - half_h
        X = r00 * x0 + r01 * y0
        Y = r10 * x0 + r11 * y0
        Z = max(focal * 0.35, r20 * x0 + r21 * y0 + cam_dist)
        return ((X * focal) / Z, (Y * focal) / Z)

    src_corners = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    projected_corners = [_project_pt(px, py) for px, py in src_corners]

    if expand:
        min_u = min(p[0] for p in projected_corners)
        max_u = max(p[0] for p in projected_corners)
        min_v = min(p[1] for p in projected_corners)
        max_v = max(p[1] for p in projected_corners)
        out_w = max(32, int(math.ceil(max_u - min_u)))
        out_h = max(32, int(math.ceil(max_v - min_v)))
        shift_u, shift_v = -min_u, -min_v
    else:
        out_w, out_h = w, h
        shift_u, shift_v = half_w, half_h

    dst_corners = [(u + shift_u, v + shift_v) for (u, v) in projected_corners]
    coeffs = find_perspective_coeffs(src_corners, dst_corners)
    if border_mode == "reflect":
        import cv2

        h_mat = np.array(
            [
                [coeffs[0], coeffs[1], coeffs[2]],
                [coeffs[3], coeffs[4], coeffs[5]],
                [coeffs[6], coeffs[7], 1.0],
            ],
            dtype=np.float64,
        )
        warped_np = cv2.warpPerspective(
            np.asarray(img),
            h_mat,
            (out_w, out_h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        warped = Image.fromarray(warped_np, mode=img.mode)
    else:
        warped = img.transform(
            (out_w, out_h),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=fill_rgb,
        )
    transformed_pts = [
        (_project_pt(px, py)[0] + shift_u, _project_pt(px, py)[1] + shift_v)
        for px, py in points
    ]
    return warped, transformed_pts


def project_3d_plane(
    img: Image.Image,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    fov_deg: float = 48.0,
    fill_rgb: Tuple[int, int, int] | Tuple[int, int, int, int] = (20, 20, 24),
    expand: bool = True,
) -> Image.Image:
    """Apply true 3D camera rotation (yaw, pitch, roll) + pinhole perspective projection."""
    warped, _ = project_3d_plane_with_points(
        img,
        [],
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        fov_deg=fov_deg,
        fill_rgb=fill_rgb,
        expand=expand,
    )
    return warped


def make_paper_background(
    width: int,
    height: int,
    rng: random.Random,
    base_rgb: Tuple[int, int, int] | None = None,
    allow_lines: bool = True,
) -> Image.Image:
    """Create paper sheet with subtle grain and optional ruled/grid lines."""
    if base_rgb is None:
        base_rgb = rng.choice(
            [
                (252, 252, 250),
                (247, 243, 234),
                (239, 241, 244),
                (253, 250, 240),
                (234, 230, 222),
            ]
        )
    img = Image.new("RGB", (width, height), base_rgb)
    if not allow_lines:
        return img

    draw = ImageDraw.Draw(img)
    pattern = rng.random()
    if pattern < 0.16:
        line_color = tuple(max(0, c - 20) for c in base_rgb)
        step = rng.randint(28, 42)
        for y in range(step, height, step):
            draw.line([(0, y), (width, y)], fill=line_color, width=1)
    elif pattern < 0.24:
        line_color = tuple(max(0, c - 16) for c in base_rgb)
        step = rng.randint(26, 36)
        for y in range(step, height, step):
            draw.line([(0, y), (width, y)], fill=line_color, width=1)
        for x in range(step, width, step):
            draw.line([(x, 0), (x, height)], fill=line_color, width=1)
    return img


def make_desk_surface(width: int, height: int, rng: random.Random) -> Tuple[Image.Image, Tuple[int, int, int]]:
    """Generate a detailed realistic desk surface (wooden planks, granite stone, or woven cloth)."""
    style = rng.choice(["wood_planks", "granite", "linen", "dark_mat"])
    if style == "wood_planks":
        base = rng.choice([(136, 98, 66), (166, 126, 86), (94, 66, 44), (118, 88, 62)])
        strip = Image.new("RGB", (192, 128), base)
        d = ImageDraw.Draw(strip)
        for y in range(0, 128, 2):
            delta = rng.randint(-15, 15)
            col = tuple(max(0, min(255, c + delta)) for c in base)
            d.line([(0, y), (192, y + rng.randint(-2, 2))], fill=col, width=rng.randint(1, 3))
        seam_y = rng.randint(40, 88)
        d.line([(0, seam_y), (192, seam_y)], fill=tuple(max(0, c - 36) for c in base), width=2)
        bg = strip.resize((width, height), Image.Resampling.BICUBIC)
    elif style == "granite":
        base = rng.choice([(78, 82, 88), (146, 142, 136), (52, 56, 62)])
        bg = Image.new("RGB", (width, height), base)
        n1 = Image.effect_noise((max(48, width // 2), max(48, height // 2)), 28).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        bg = Image.blend(bg, n1.convert("RGB"), 0.24)
    elif style == "dark_mat":
        base = rng.choice([(34, 38, 46), (42, 46, 52), (28, 34, 30)])
        bg = Image.new("RGB", (width, height), base)
        n = Image.effect_noise((max(32, width // 3), max(32, height // 3)), 14).resize(
            (width, height), Image.Resampling.BILINEAR
        )
        bg = Image.blend(bg, n.convert("RGB"), 0.12)
    else:
        base = rng.choice([(192, 186, 176), (112, 122, 134), (165, 152, 136)])
        bg = Image.new("RGB", (width, height), base)
        d = ImageDraw.Draw(bg)
        c_dark = tuple(max(0, c - 12) for c in base)
        for y in range(0, height, 6):
            d.line([(0, y), (width, y)], fill=c_dark, width=1)
        for x in range(0, width, 6):
            d.line([(x, 0), (x, height)], fill=c_dark, width=1)
    return bg, base


def mod_crumple_folds(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Simulate crumpled paper creases and subtle wavy mesh distortion."""
    w, h = img.size
    gw, gh = 96, 96
    noise = Image.effect_noise((gw, gh), 38.0 * scale)
    fold_map = Image.new("L", (gw, gh), 246)
    d = ImageDraw.Draw(fold_map)
    for _ in range(rng.randint(3, 8)):
        x1, y1 = rng.randint(0, gw), rng.randint(0, gh)
        x2, y2 = rng.randint(0, gw), rng.randint(0, gh)
        shade = rng.randint(int(180 - 25 * scale), 232)
        d.line([(x1, y1), (x2, y2)], fill=shade, width=rng.randint(1, 3))
    fold_map = Image.blend(fold_map, noise, 0.25).filter(ImageFilter.GaussianBlur(radius=1.8))
    shade_full = fold_map.resize((w, h), Image.Resampling.BICUBIC).convert("RGB")
    out = ImageChops.multiply(img, shade_full)

    cols, rows = 4, 4
    cw, ch = w / cols, h / rows
    amp = min(5.0, max(1.8, min(w, h) * 0.007 * scale))
    pts = [
        [
            (
                cx * cw + (rng.uniform(-amp, amp) if 0 < cx < cols else 0.0),
                cy * ch + (rng.uniform(-amp, amp) if 0 < cy < rows else 0.0),
            )
            for cx in range(cols + 1)
        ]
        for cy in range(rows + 1)
    ]
    mesh = []
    for cy in range(rows):
        for cx in range(cols):
            box = (int(cx * cw), int(cy * ch), int((cx + 1) * cw), int((cy + 1) * ch))
            quad = (
                pts[cy][cx][0], pts[cy][cx][1],
                pts[cy + 1][cx][0], pts[cy + 1][cx][1],
                pts[cy + 1][cx + 1][0], pts[cy + 1][cx + 1][1],
                pts[cy][cx + 1][0], pts[cy][cx + 1][1],
            )
            mesh.append((box, quad))
    return out.transform((w, h), Image.Transform.MESH, mesh, resample=Image.Resampling.BICUBIC)


def mod_backside_bleedthrough(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Simulate faint, offset, blurred grayscale bleed-through from the reverse side of paper."""
    mirrored_gray = ImageOps.mirror(img).convert("L")
    dx = rng.randint(10, 32) * rng.choice([-1, 1])
    dy = rng.randint(8, 26) * rng.choice([-1, 1])
    shifted = ImageChops.offset(mirrored_gray, dx, dy).filter(
        ImageFilter.GaussianBlur(radius=rng.uniform(2.2, 3.6))
    )
    arr = np.asarray(shifted, dtype=np.float32)
    # Soften strong borders/text into faint paper-tone ghosts [196, 255].
    ghost = np.clip(196.0 + (arr / 255.0) * 59.0, 196.0, 255.0).astype(np.uint8)
    ghost_rgb = Image.fromarray(ghost, mode="L").convert("RGB")
    alpha = min(0.11, 0.04 + 0.06 * scale)
    return Image.blend(img, ImageChops.multiply(img, ghost_rgb), alpha)


def mod_shadow_cast(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    w, h = img.size
    if rng.random() < 0.50:
        angle = rng.uniform(0, 2 * math.pi)
        dx, dy = math.cos(angle), math.sin(angle)
        gw, gh = 64, 64
        nx = np.linspace(-0.5, 0.5, gw, dtype=np.float32)[None, :]
        ny = np.linspace(-0.5, 0.5, gh, dtype=np.float32)[:, None]
        proj = nx * dx + ny * dy
        strength = 0.30 + 0.52 * scale
        arr = np.clip(255.0 - strength * (proj + 0.6) * 85.0, 125.0, 255.0).astype(np.uint8)
        mask = Image.fromarray(arr, mode="L").resize((w, h), Image.Resampling.BILINEAR).convert("RGB")
        return ImageChops.multiply(img, mask)

    gw, gh = 160, 160
    shadow = Image.new("L", (gw, gh), 255)
    d = ImageDraw.Draw(shadow)
    poly = [
        (rng.randint(-20, gw // 2), rng.randint(-20, gh)),
        (rng.randint(gw // 3, gw + 20), rng.randint(-20, gh // 2)),
        (rng.randint(gw // 2, gw + 20), rng.randint(gh // 2, gh + 20)),
        (rng.randint(-20, gw // 2), rng.randint(gh // 2, gh + 20)),
    ]
    d.polygon(poly, fill=int(max(132, 212 - 60 * scale)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=rng.uniform(3.0, 6.5)))
    mask = shadow.resize((w, h), Image.Resampling.BILINEAR).convert("RGB")
    return ImageChops.multiply(img, mask)


def mod_glare_flash(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Apply gentle capped screen/additive specular glow so underlying text retains legible contrast."""
    w, h = img.size
    gw, gh = 128, 128
    glow = Image.new("L", (gw, gh), 0)
    d = ImageDraw.Draw(glow)
    cx, cy = rng.randint(18, gw - 18), rng.randint(18, gh - 18)
    rx, ry = rng.randint(18, 48), rng.randint(14, 42)
    d.ellipse([(cx - rx, cy - ry), (cx + rx, cy + ry)], fill=255)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=rng.uniform(11.0, 22.0)))
    glow_arr = np.asarray(glow.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    max_val = float(glow_arr.max())
    if max_val > 1e-4:
        glow_arr = glow_arr / max_val
    peak_alpha = min(0.30, 0.14 + 0.15 * scale)
    alpha = (glow_arr * peak_alpha)[..., None]

    arr = np.asarray(img, dtype=np.float32)
    highlight = np.array([255.0, 253.0, 246.0], dtype=np.float32)
    out = arr + (highlight - arr) * alpha
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def mod_ink_fade_streaks(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    w, h = img.size
    gw, gh = 128, 128
    mask = Image.new("L", (gw, gh), 0)
    d = ImageDraw.Draw(mask)
    horizontal = rng.random() < 0.65
    for _ in range(rng.randint(2, 5)):
        alpha = rng.randint(int(35 + 30 * scale), int(85 + 55 * scale))
        if horizontal:
            y = rng.randint(0, gh - 1)
            d.rectangle([(0, y), (gw, y + rng.randint(1, 4))], fill=min(155, alpha))
        else:
            x = rng.randint(0, gw - 1)
            d.rectangle([(x, 0), (x + rng.randint(1, 4), gh)], fill=min(155, alpha))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.9)).resize((w, h), Image.Resampling.BILINEAR)
    pale = ImageEnhance.Brightness(img).enhance(1.26)
    return Image.composite(pale, img, mask)


def mod_moire_screen_grid(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Vectorized subtle tilted high-frequency LCD moire interference (<= 10% modulation)."""
    w, h = img.size
    hw, hh = max(64, w // 2), max(64, h // 2)
    theta = rng.uniform(0.18, 0.92)
    freq = rng.uniform(0.9, 1.8)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    xs = np.arange(hw, dtype=np.float32) * (freq * math.cos(theta)) + phase
    ys = (np.arange(hh, dtype=np.float32) * (freq * math.sin(theta)))[:, None]
    sx, cx = np.sin(xs)[None, :], np.cos(xs)[None, :]
    sy, cy = np.sin(ys), np.cos(ys)
    wave = 0.5 + 0.5 * (sx * cy + cx * sy)
    amp_byte = min(25.0, 11.0 + 13.0 * scale)  # <= 10% peak darkening (25/255)
    mask_u8 = np.clip(255.0 - amp_byte * wave, 229.0, 255.0).astype(np.uint8)
    mask_rgb = Image.fromarray(mask_u8, mode="L").resize((w, h), Image.Resampling.BILINEAR).convert("RGB")
    return ImageChops.multiply(img, mask_rgb)


def mod_crt_scanlines(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Vectorized mild scanline attenuation (~6-10% depth) preserving stroke continuity."""
    w, h = img.size
    step = rng.choice([3, 4])
    amp = min(0.10, 0.055 + 0.045 * scale)
    dark_val = int(round(255.0 * (1.0 - amp)))
    band = np.full((h, 1), 255, dtype=np.uint8)
    band[step - 1 :: step, 0] = dark_val
    mask = Image.fromarray(np.broadcast_to(band, (h, w)).copy(), mode="L").convert("RGB")
    return ImageChops.multiply(img, mask)


def mod_subpixel_cleartype(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Simulate subtle YUV 4:2:0 chroma subsampling and ClearType LCD subpixel edge fringing."""
    w, h = img.size
    out = img
    # 1. YUV 4:2:0 chroma subsampling (common across screenshots, WebP/JPEG, remote desktop)
    y_ch, cb_ch, cr_ch = out.convert("YCbCr").split()
    cw = max(16, w // 2)
    ch = max(16, h // 2)
    cb_sub = cb_ch.resize((cw, ch), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    cr_sub = cr_ch.resize((cw, ch), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    yuv_out = Image.merge("YCbCr", (y_ch, cb_sub, cr_sub)).convert("RGB")
    out = Image.blend(out, yuv_out, min(0.90, 0.45 + 0.45 * scale))

    # 2. Subtle ClearType-style RGB subpixel edge shift (<= 0.18 blend on R/B channels)
    if rng.random() < 0.65:
        r_ch, g_ch, b_ch = out.split()
        r_shift = ImageChops.offset(r_ch, 1, 0)
        b_shift = ImageChops.offset(b_ch, -1, 0)
        fringe = Image.merge("RGB", (r_shift, g_ch, b_shift))
        out = Image.blend(out, fringe, min(0.18, 0.08 + 0.10 * scale))
    return out


def mod_depth_of_field(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Simulate real camera shallow depth of field across tilted planes (one edge crisp, far edge blurred)."""
    w, h = img.size
    blurred = img.filter(ImageFilter.GaussianBlur(radius=0.8 + 1.0 * scale))
    angle = rng.uniform(0, 2 * math.pi)
    dx, dy = math.cos(angle), math.sin(angle)
    gw, gh = 64, 64
    nx = np.linspace(-0.5, 0.5, gw, dtype=np.float32)[None, :]
    ny = np.linspace(-0.5, 0.5, gh, dtype=np.float32)[:, None]
    focus_center = rng.uniform(-0.2, 0.2)
    dist = np.abs((nx * dx + ny * dy) - focus_center)
    arr = np.clip(dist * (300.0 * scale), 0.0, 255.0).astype(np.uint8)
    mask = Image.fromarray(arr, mode="L").resize((w, h), Image.Resampling.BILINEAR)
    return Image.composite(blurred, img, mask)


def mod_lens_vignette(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Apply subtle natural optical lens vignetting near corners."""
    w, h = img.size
    gw, gh = 64, 64
    nx = np.linspace(-0.5, 0.5, gw, dtype=np.float32)[None, :]
    ny = np.linspace(-0.5, 0.5, gh, dtype=np.float32)[:, None]
    r2 = (nx * nx + ny * ny) * 2.0
    strength = 0.22 + 0.38 * scale
    arr = np.clip(255.0 * (1.0 - strength * r2), 145.0, 255.0).astype(np.uint8)
    vig = Image.fromarray(arr, mode="L").resize((w, h), Image.Resampling.BICUBIC).convert("RGB")
    return ImageChops.multiply(img, vig)


def mod_chromatic_aberration(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Simulate subtle RGB lens / game-postprocess chromatic fringe shift."""
    shift = 1
    r, g, b = img.split()
    r_shifted = ImageChops.offset(r, shift, 0)
    b_shifted = ImageChops.offset(b, -shift, 0)
    fringe = Image.merge("RGB", (r_shifted, g, b_shifted))
    return Image.blend(img, fringe, min(0.85, 0.45 + 0.40 * scale))


def mod_defocus_blur(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    radius = min(0.95, rng.uniform(0.28, 0.45 + 0.50 * scale))
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def mod_motion_blur(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Apply slight angled 3-5px directional camera motion blur."""
    length = rng.choice([3, 4, 5])
    theta = rng.uniform(0.0, math.pi)
    dx, dy = math.cos(theta), math.sin(theta)
    ksize = 5
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    half = (length - 1) * 0.5
    steps = max(9, length * 3)
    for i in range(steps):
        t = -half + (i / max(1, steps - 1)) * (2.0 * half)
        kx = int(round(2.0 + t * dx))
        ky = int(round(2.0 + t * dy))
        if 0 <= kx < ksize and 0 <= ky < ksize:
            kernel[ky, kx] += 1.0
    kernel[2, 2] += 0.35
    total = float(kernel.sum())
    weights = (kernel / max(1e-6, total)).ravel().tolist()
    blurred = img.filter(ImageFilter.Kernel((ksize, ksize), weights, scale=1.0))
    return Image.blend(img, blurred, min(0.55, 0.25 + 0.28 * scale))


def mod_sensor_noise(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    """Add realistic camera sensor luminance + RGB chroma grain."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    np_rng = np.random.default_rng(rng.getrandbits(32))
    luma_std = 3.2 + 5.0 * scale
    chroma_std = 2.8 + 4.8 * scale
    luma_noise = np_rng.normal(0.0, luma_std, size=(h, w, 1)).astype(np.float32)
    chroma_noise = np_rng.normal(0.0, chroma_std, size=(h, w, 3)).astype(np.float32)
    noisy = arr + luma_noise + chroma_noise
    return Image.fromarray(np.clip(noisy, 0.0, 255.0).astype(np.uint8))


def mod_color_shift_contrast(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    out = ImageEnhance.Contrast(img).enhance(rng.uniform(max(0.76, 0.92 - 0.16 * scale), 1.08 + 0.12 * scale))
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(max(0.80, 0.92 - 0.12 * scale), 1.05 + 0.05 * scale))
    if rng.random() < 0.60:
        tint_rgb = rng.choice([(255, 238, 206), (208, 230, 255), (238, 255, 234)])
        tint = Image.new("RGB", out.size, tint_rgb)
        out = Image.blend(out, tint, min(0.12, 0.04 + 0.07 * scale))
    return out


def mod_downscale_upscale(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    w, h = img.size
    factor = rng.uniform(max(0.62, 0.88 - 0.22 * scale), 0.93)
    small = img.resize((max(32, int(w * factor)), max(32, int(h * factor))), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BICUBIC)


def mod_jpeg_recompress(img: Image.Image, rng: random.Random, scale: float) -> Image.Image:
    q_min = max(45, int(74 - 28 * scale))
    q_max = max(q_min + 8, int(88 - 18 * scale))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(q_min, q_max))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


MODIFIER_FUNCTIONS: Dict[str, Callable[..., Image.Image]] = {
    "crumple_folds": mod_crumple_folds,
    "backside_bleedthrough": mod_backside_bleedthrough,
    "shadow_cast": mod_shadow_cast,
    "glare_flash": mod_glare_flash,
    "ink_fade_streaks": mod_ink_fade_streaks,
    "moire_screen_grid": mod_moire_screen_grid,
    "crt_scanlines": mod_crt_scanlines,
    "subpixel_cleartype": mod_subpixel_cleartype,
    "depth_of_field": mod_depth_of_field,
    "lens_vignette": mod_lens_vignette,
    "chromatic_aberration": mod_chromatic_aberration,
    "defocus_blur": mod_defocus_blur,
    "motion_blur": mod_motion_blur,
    "sensor_noise": mod_sensor_noise,
    "color_shift_contrast": mod_color_shift_contrast,
    "downscale_upscale": mod_downscale_upscale,
    "jpeg_recompress": mod_jpeg_recompress,
}

PIPELINE_ORDER = (
    "backside_bleedthrough",
    "ink_fade_streaks",
    "crumple_folds",
    "moire_screen_grid",
    "crt_scanlines",
    "shadow_cast",
    "glare_flash",
    "depth_of_field",
    "chromatic_aberration",
    "lens_vignette",
    "color_shift_contrast",
    "defocus_blur",
    "motion_blur",
    "downscale_upscale",
    "subpixel_cleartype",
    "sensor_noise",
    "jpeg_recompress",
)


def sample_noise_spec(
    source_type: str,
    rng: random.Random,
    forced_intensity: str | None = None,
    profile: str = "balanced",
) -> NoiseSpec:
    """Independently sample intensity tier and legibility-capped subset of eligible modifiers."""
    if profile not in INTENSITY_WEIGHTS_BY_PROFILE:
        raise ValueError(f"Unknown profile: {profile}")
    if forced_intensity is not None:
        intensity = forced_intensity
    else:
        weights = INTENSITY_WEIGHTS_BY_PROFILE[profile][source_type]
        intensity = rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]

    if intensity == "pristine":
        return NoiseSpec(source_type=source_type, intensity=intensity, applied_modifiers=())

    if profile == "uniform":
        # Unrestricted independent modifier sampling across all degradations and source types.
        pool = list(MODIFIER_FUNCTIONS.keys())
        prob_map = {"light": 0.15, "medium": 0.28, "heavy_combo": 0.42}
        p_mod = prob_map[intensity]
        chosen = {mod_name for mod_name in pool if rng.random() < p_mod}
        if not chosen:
            chosen.add(rng.choice(pool))
        ordered = tuple(m for m in PIPELINE_ORDER if m in chosen)
        return NoiseSpec(source_type=source_type, intensity=intensity, applied_modifiers=ordered)

    pool = list(MODIFIER_POOL_BY_SOURCE[source_type])
    if intensity == "light":
        k = rng.randint(1, min(2, len(pool)))
    elif intensity == "medium":
        k = rng.randint(min(2, len(pool)), min(4, len(pool)))
    else:  # heavy_combo: capped at 4..5 with mutual exclusion so scenes stay human-readable
        k = rng.randint(min(4, len(pool)), min(5, len(pool)))

    rng.shuffle(pool)
    chosen: set[str] = set()
    for mod_name in pool:
        if len(chosen) >= k:
            break
        conflict = False
        for grp in _MUTUALLY_EXCLUSIVE_GROUPS:
            if mod_name in grp and any(other in chosen for other in grp):
                conflict = True
                break
        if not conflict:
            chosen.add(mod_name)

    ordered = tuple(m for m in PIPELINE_ORDER if m in chosen)
    return NoiseSpec(source_type=source_type, intensity=intensity, applied_modifiers=ordered)


def apply_noise_spec(
    img: Image.Image,
    spec: NoiseSpec,
    rng: random.Random,
) -> Image.Image:
    """Execute sampled noise modifiers in physical order with stack damping for legibility."""
    if spec.intensity == "pristine" or not spec.applied_modifiers:
        return img

    scale_map = {"light": 0.45, "medium": 0.72, "heavy_combo": 0.90}
    base_scale = scale_map[spec.intensity]
    stack_damp = 1.0 / (1.0 + 0.10 * max(0, len(spec.applied_modifiers) - 2))

    out = img
    for mod_name in spec.applied_modifiers:
        fn = MODIFIER_FUNCTIONS[mod_name]
        mod_scale = max(0.28, min(0.95, base_scale * stack_damp * rng.uniform(0.72, 1.12)))
        out = fn(out, rng, mod_scale)
    return out
