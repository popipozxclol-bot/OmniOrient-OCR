"""Run local OmniOrient PP-OCRv5 (det + rec, CPU/GPU) on any image path (including Cyrillic paths)."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PADDLE_REPO = PROJECT_ROOT / "third_party" / "PaddleOCR"
DEFAULT_DET_DIR = PROJECT_ROOT / "models" / "v1_ppocrv5" / "output" / "det_infer"
DEFAULT_REC_DIR = PROJECT_ROOT / "models" / "v1_ppocrv5" / "output" / "rec_infer"
DEFAULT_DICT = PROJECT_ROOT / "assets" / "ppocrv5_eslav_dict.txt"

UI_MAX_SIDE_THRESHOLD = 1600
UI_UPSCALE_FACTOR = 2.0
UI_DET_DB_THRESH = 0.25
UI_DET_DB_BOX_THRESH = 0.45
UI_DET_DB_UNCLIP_RATIO = 1.75
UI_DET_LIMIT_SIDE_LEN = 1280
UI_CROP_PAD_RATIO = 0.20
UI_CROP_MIN_PAD_PX = 2.5
UI_CROP_MAX_PAD_PX = 4.5
DEFAULT_DET_DB_THRESH = 0.3
DEFAULT_DET_DB_BOX_THRESH = 0.6
DEFAULT_DET_DB_UNCLIP_RATIO = 1.5
DEFAULT_DET_LIMIT_SIDE_LEN = 1280
DEFAULT_REC_BATCH_NUM = 6
REC_BASE_WH_RATIO = 320.0 / 48.0
DEFAULT_BACKEND = "auto"
SUPPORTED_BACKENDS = ("auto", "paddle", "onnx")


def find_onnx_model(
    model_dir: Path,
    candidates: Sequence[str] = ("inference.onnx", "model.onnx"),
) -> Optional[Path]:
    """Return an ONNX file path inside model_dir (or model_dir itself if it is a .onnx file)."""
    path = Path(model_dir)
    if path.is_file() and path.suffix.lower() == ".onnx":
        return path
    for name in candidates:
        cand = path / name
        if cand.is_file():
            return cand
    return None


def resolve_backend(
    det_dir: Path,
    rec_dir: Path,
    backend: str = DEFAULT_BACKEND,
) -> Tuple[str, Optional[Path], Optional[Path]]:
    """Resolve effective inference backend ('onnx' or 'paddle') and optional ONNX model paths."""
    choice = (backend or DEFAULT_BACKEND).strip().lower()
    if choice not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_BACKENDS}")

    if choice == "paddle":
        return "paddle", None, None

    det_onnx = find_onnx_model(Path(det_dir), ("det.onnx", "inference.onnx", "model.onnx"))
    rec_onnx = find_onnx_model(Path(rec_dir), ("rec.onnx", "inference.onnx", "model.onnx"))

    if choice == "onnx":
        missing = []
        if det_onnx is None:
            missing.append(f"det ({det_dir})")
        if rec_onnx is None:
            missing.append(f"rec ({rec_dir})")
        if missing:
            raise FileNotFoundError(f"ONNX backend requested, but .onnx file not found for: {', '.join(missing)}")
        if importlib.util.find_spec("onnxruntime") is None:
            raise ImportError("ONNX backend requested, but onnxruntime is not installed")
        return "onnx", det_onnx, rec_onnx

    # auto: prefer ONNX when both exported ONNX files and onnxruntime are available.
    if det_onnx is not None and rec_onnx is not None and importlib.util.find_spec("onnxruntime") is not None:
        return "onnx", det_onnx, rec_onnx
    return "paddle", None, None


def _ensure_paddle_repo_on_path() -> None:
    repo_str = str(PADDLE_REPO)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def resolve_rec_image_shape(rec_dir: Optional[Path], default: str = "3, 48, 320") -> str:
    """Read trained RecResizeImg shape from rec_dir/inference.yml so inference matches training width."""
    if rec_dir is None:
        return default
    yml_path = Path(rec_dir) / "inference.yml"
    if not yml_path.is_file():
        return default
    try:
        import yaml

        cfg = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
        for op in cfg.get("PreProcess", {}).get("transform_ops", []) or []:
            if isinstance(op, dict) and "RecResizeImg" in op:
                shp = op["RecResizeImg"].get("image_shape")
                if isinstance(shp, (list, tuple)) and len(shp) == 3:
                    return f"{int(shp[0])}, {int(shp[1])}, {int(shp[2])}"
    except Exception:
        pass
    return default


def resolve_cpu_threads(cpu_threads: Optional[int] = None) -> int:
    """Return bounded CPU thread count to avoid oversubscribing low-core CPUs."""
    if cpu_threads is not None:
        return max(1, int(cpu_threads))
    return min(8, os.cpu_count() or 4)


def to_ascii_short_path(path: Path) -> str:
    """Return Windows 8.3 short path so Paddle C++ inference handles non-ASCII folders safely."""
    s = str(path.resolve())
    if sys.platform == "win32":
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(s, buf, 1024) > 0 and buf.value:
            return buf.value
    return s


def imread_unicode(path: Path) -> np.ndarray:
    """Load BGR image from any Unicode path without OpenCV fopen ASCII restriction."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if im is None or im.size == 0:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return im


def imwrite_unicode(path: Path, im: np.ndarray) -> None:
    """Save BGR image to any Unicode path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, im)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def maybe_upscale_image(
    im_bgr: np.ndarray,
    enabled: bool,
    max_side_threshold: int = UI_MAX_SIDE_THRESHOLD,
    scale_factor: float = UI_UPSCALE_FACTOR,
) -> Tuple[np.ndarray, float, float]:
    """Upscale small UI screenshots with LANCZOS and return (image, scale_x, scale_y)."""
    h, w = im_bgr.shape[:2]
    if not enabled or scale_factor <= 1.0 or max(h, w) >= max_side_threshold:
        return im_bgr, 1.0, 1.0
    new_w = max(1, int(round(w * scale_factor)))
    new_h = max(1, int(round(h * scale_factor)))
    pil_rgb = Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
    upscaled = pil_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    out_bgr = cv2.cvtColor(np.asarray(upscaled), cv2.COLOR_RGB2BGR)
    return out_bgr, new_w / float(w), new_h / float(h)


def rescale_boxes(
    boxes: Sequence[Any],
    scale_x: float,
    scale_y: float,
    orig_w: int,
    orig_h: int,
) -> List[List[List[float]]]:
    """Map detected polygon coordinates back to original image dimensions and clip bounds."""
    max_x = float(max(0, orig_w - 1))
    max_y = float(max(0, orig_h - 1))
    inv_x = 1.0 / scale_x if scale_x > 0 else 1.0
    inv_y = 1.0 / scale_y if scale_y > 0 else 1.0
    rescaled: List[List[List[float]]] = []
    for box in boxes:
        pts: List[List[float]] = []
        for pt in box:
            x = min(max(float(pt[0]) * inv_x, 0.0), max_x)
            y = min(max(float(pt[1]) * inv_y, 0.0), max_y)
            pts.append([x, y])
        rescaled.append(pts)
    return rescaled


def build_aspect_ratio_batches(
    crops: Sequence[np.ndarray],
    max_batch_num: int = DEFAULT_REC_BATCH_NUM,
    base_wh_ratio: float = REC_BASE_WH_RATIO,
    max_ratio_spread: float = 1.10,
    max_batch_wh_ratio: float = 8.0,
) -> List[List[Tuple[int, np.ndarray]]]:
    """Group aspect-ratio-sorted crops into tight width buckets to avoid wide-line padding blowup."""
    if not crops:
        return []
    cap_limit = max(1, int(max_batch_num))
    indexed = sorted(
        enumerate(crops),
        key=lambda item: item[1].shape[1] / max(1.0, float(item[1].shape[0])),
    )
    batches: List[List[Tuple[int, np.ndarray]]] = []
    cur: List[Tuple[int, np.ndarray]] = []
    cur_eff_min = 0.0
    for orig_idx, crop in indexed:
        h, w = crop.shape[:2]
        wh_ratio = w / max(1.0, float(h))
        eff_ratio = max(base_wh_ratio, wh_ratio)
        # Wide lines run as singletons so they neither pad shorter crops nor suffer cross-crop padding artifacts.
        batch_cap = 1 if wh_ratio > max_batch_wh_ratio else cap_limit
        if not cur:
            cur = [(orig_idx, crop)]
            cur_eff_min = eff_ratio
        elif len(cur) < batch_cap and eff_ratio <= cur_eff_min * max_ratio_spread:
            cur.append((orig_idx, crop))
        else:
            batches.append(cur)
            cur = [(orig_idx, crop)]
            cur_eff_min = eff_ratio
    if cur:
        batches.append(cur)
    return batches


def recognize_crops_bucketed(
    text_recognizer: Any,
    crops: Sequence[np.ndarray],
    max_batch_num: int = DEFAULT_REC_BATCH_NUM,
    base_wh_ratio: float = REC_BASE_WH_RATIO,
    max_ratio_spread: float = 1.10,
    max_batch_wh_ratio: float = 8.0,
) -> Tuple[List[Tuple[str, float]], float]:
    """Recognize crops in aspect-ratio buckets and return results in original crop order."""
    if not crops:
        return [], 0.0
    batches = build_aspect_ratio_batches(
        crops,
        max_batch_num=max_batch_num,
        base_wh_ratio=base_wh_ratio,
        max_ratio_spread=max_ratio_spread,
        max_batch_wh_ratio=max_batch_wh_ratio,
    )
    results: List[Tuple[str, float]] = [("", 0.0)] * len(crops)
    t0 = time.perf_counter()
    for batch in batches:
        batch_imgs = [im for _, im in batch]
        batch_res, _ = text_recognizer(batch_imgs)
        for (orig_idx, _), rec_item in zip(batch, batch_res):
            results[orig_idx] = (str(rec_item[0]), float(rec_item[1]))
    return results, time.perf_counter() - t0


def draw_predictions(im_bgr: np.ndarray, items: List[Dict[str, Any]]) -> np.ndarray:
    """Draw detected polygons and numbered indices for visual inspection."""
    vis = im_bgr.copy()
    for item in items:
        pts = np.rint(np.array(item["box"], dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 90), thickness=2)
    pil_im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_im)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for item in items:
        x0, y0 = item["box"][0]
        label = f"#{item['idx']} {item['score']:.2f}"
        tx = max(0, int(round(x0)))
        ty = max(0, int(round(y0)) - 16)
        draw.rectangle([tx, ty, tx + len(label) * 7 + 4, ty + 15], fill=(0, 150, 60))
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255), font=font)
    return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)


def expand_quad_vertically(
    box: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    pad_ratio: float = UI_CROP_PAD_RATIO,
    min_pad_px: float = UI_CROP_MIN_PAD_PX,
    max_pad_px: float = UI_CROP_MAX_PAD_PX,
) -> np.ndarray:
    """Expand a 4-point quad along its local height axis so ascenders/descenders are not clipped."""
    pts = np.array(box, dtype=np.float32).copy()
    if pts.shape != (4, 2) or (pad_ratio <= 0.0 and min_pad_px <= 0.0):
        return pts

    v_left = pts[3] - pts[0]
    v_right = pts[2] - pts[1]
    h_left = float(np.linalg.norm(v_left))
    h_right = float(np.linalg.norm(v_right))
    if h_left < 1e-3 or h_right < 1e-3:
        return pts

    n_left = v_left / h_left
    n_right = v_right / h_right
    box_h = 0.5 * (h_left + h_right)
    pad = max(float(min_pad_px), box_h * float(pad_ratio))
    if max_pad_px > 0.0:
        pad = min(pad, float(max_pad_px))

    pts[0] -= n_left * pad
    pts[1] -= n_right * pad
    pts[2] += n_right * pad
    pts[3] += n_left * pad
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(max(0, img_w - 1)))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(max(0, img_h - 1)))
    return pts


def build_text_system(
    det_dir: Path,
    rec_dir: Path,
    dict_path: Path,
    use_gpu: bool,
    det_limit_side_len: int,
    det_db_thresh: float,
    det_db_box_thresh: float,
    drop_score: float,
    rec_batch_num: int = DEFAULT_REC_BATCH_NUM,
    cpu_threads: Optional[int] = None,
    enable_mkldnn: bool = False,
    det_db_unclip_ratio: float = DEFAULT_DET_DB_UNCLIP_RATIO,
    backend: str = DEFAULT_BACKEND,
):
    _ensure_paddle_repo_on_path()
    import tools.infer.utility as infer_utility
    from tools.infer.predict_system import TextSystem

    eff_backend, det_onnx, rec_onnx = resolve_backend(det_dir, rec_dir, backend=backend)
    rec_cfg_dir = rec_dir if Path(rec_dir).is_dir() else Path(rec_dir).parent
    threads = resolve_cpu_threads(cpu_threads)

    args = infer_utility.init_args().parse_args([])
    args.use_gpu = use_gpu
    args.use_angle_cls = False
    args.det_algorithm = "DB"
    args.det_limit_side_len = det_limit_side_len
    args.det_limit_type = "max"
    args.det_db_thresh = det_db_thresh
    args.det_db_box_thresh = det_db_box_thresh
    args.det_db_unclip_ratio = float(det_db_unclip_ratio)
    args.rec_algorithm = "SVTR_LCNet"
    args.rec_image_shape = resolve_rec_image_shape(rec_cfg_dir)
    args.rec_char_dict_path = to_ascii_short_path(dict_path)
    args.use_space_char = True
    args.rec_batch_num = max(1, int(rec_batch_num))
    args.drop_score = drop_score
    args.show_log = False
    args.cpu_threads = threads

    if eff_backend == "onnx":
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = threads
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        args.use_onnx = True
        args.onnx_sess_options = sess_options
        args.onnx_providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        args.det_model_dir = to_ascii_short_path(det_onnx)
        args.rec_model_dir = to_ascii_short_path(rec_onnx)
    else:
        args.det_model_dir = to_ascii_short_path(det_dir)
        args.rec_model_dir = to_ascii_short_path(rec_dir)
        args.enable_mkldnn = bool(enable_mkldnn) and not use_gpu

    return TextSystem(args)


def run_ocr(
    text_sys: Any,
    im_bgr: np.ndarray,
    ui_preset: bool = False,
    rec_batch_num: int = DEFAULT_REC_BATCH_NUM,
    use_gpu: bool = False,
    crop_pad_ratio: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Run detection + bucketed recognition with optional UI upscaling and coordinate rescaling."""
    _ensure_paddle_repo_on_path()
    from tools.infer.predict_system import sorted_boxes
    from tools.infer.utility import get_minarea_rect_crop, get_rotate_crop_image

    t0 = time.perf_counter()
    orig_h, orig_w = im_bgr.shape[:2]
    work_im, scale_x, scale_y = maybe_upscale_image(im_bgr, enabled=ui_preset)
    work_h, work_w = work_im.shape[:2]

    dt_boxes, det_elapsed = text_sys.text_detector(work_im)
    if dt_boxes is None or len(dt_boxes) == 0:
        return [], {
            "det": float(det_elapsed or 0.0),
            "rec": 0.0,
            "cls": 0.0,
            "all": time.perf_counter() - t0,
        }

    dt_boxes = sorted_boxes(dt_boxes)
    det_box_type = getattr(getattr(text_sys, "args", None), "det_box_type", "quad")
    eff_pad_ratio = UI_CROP_PAD_RATIO if (crop_pad_ratio is None and ui_preset) else float(crop_pad_ratio or 0.0)
    eff_min_pad = UI_CROP_MIN_PAD_PX if eff_pad_ratio > 0.0 else 0.0
    crops: List[np.ndarray] = []
    for box in dt_boxes:
        tmp_box = (
            expand_quad_vertically(box, work_w, work_h, pad_ratio=eff_pad_ratio, min_pad_px=eff_min_pad)
            if (det_box_type == "quad" and eff_pad_ratio > 0.0)
            else np.array(box, dtype=np.float32).copy()
        )
        crop = (
            get_rotate_crop_image(work_im, tmp_box)
            if det_box_type == "quad"
            else get_minarea_rect_crop(work_im, tmp_box)
        )
        crops.append(crop)

    cls_elapsed = 0.0
    if getattr(text_sys, "use_angle_cls", False):
        crops, _, cls_elapsed = text_sys.text_classifier(crops)

    max_ratio_spread = 1.20 if use_gpu else 1.10
    max_batch_wh_ratio = 64.0 if use_gpu else 8.0
    rec_shape = getattr(getattr(text_sys, "text_recognizer", None), "rec_image_shape", None)
    if isinstance(rec_shape, (list, tuple)) and len(rec_shape) == 3 and rec_shape[1] > 0:
        base_wh_ratio = float(rec_shape[2]) / float(rec_shape[1])
    else:
        base_wh_ratio = REC_BASE_WH_RATIO
    rec_res, rec_elapsed = recognize_crops_bucketed(
        text_sys.text_recognizer,
        crops,
        max_batch_num=rec_batch_num,
        base_wh_ratio=base_wh_ratio,
        max_ratio_spread=max_ratio_spread,
        max_batch_wh_ratio=max_batch_wh_ratio,
    )

    rescaled_boxes = rescale_boxes(dt_boxes, scale_x, scale_y, orig_w=orig_w, orig_h=orig_h)
    drop_score = float(getattr(text_sys, "drop_score", 0.0))
    items: List[Dict[str, Any]] = []
    for box_pts, (txt, score) in zip(rescaled_boxes, rec_res):
        if score >= drop_score:
            items.append(
                {
                    "idx": len(items) + 1,
                    "text": txt,
                    "score": float(score),
                    "box": box_pts,
                }
            )

    return items, {
        "det": float(det_elapsed),
        "rec": float(rec_elapsed),
        "cls": float(cls_elapsed),
        "all": time.perf_counter() - t0,
    }


def resolve_inference_params(args: argparse.Namespace) -> Tuple[float, float, int]:
    """Resolve effective DB thresholds and CPU threads considering --ui-preset."""
    det_db_thresh = (
        args.det_db_thresh
        if args.det_db_thresh is not None
        else (UI_DET_DB_THRESH if args.ui_preset else DEFAULT_DET_DB_THRESH)
    )
    det_db_box_thresh = (
        args.det_db_box_thresh
        if args.det_db_box_thresh is not None
        else (UI_DET_DB_BOX_THRESH if args.ui_preset else DEFAULT_DET_DB_BOX_THRESH)
    )
    cpu_threads = resolve_cpu_threads(args.cpu_threads)
    return det_db_thresh, det_db_box_thresh, cpu_threads


def resolve_det_geometry_params(args: argparse.Namespace) -> Tuple[int, float]:
    """Resolve det_limit_side_len and det_db_unclip_ratio considering --ui-preset."""
    limit_side = getattr(args, "det_limit_side_len", None)
    det_limit_side_len = (
        int(limit_side)
        if limit_side is not None
        else (UI_DET_LIMIT_SIDE_LEN if args.ui_preset else DEFAULT_DET_LIMIT_SIDE_LEN)
    )
    unclip = getattr(args, "det_db_unclip_ratio", None)
    det_db_unclip_ratio = (
        float(unclip)
        if unclip is not None
        else (UI_DET_DB_UNCLIP_RATIO if args.ui_preset else DEFAULT_DET_DB_UNCLIP_RATIO)
    )
    return det_limit_side_len, det_db_unclip_ratio


def main() -> None:
    ap = argparse.ArgumentParser(description="Local OmniOrient PP-OCRv5 inference.")
    ap.add_argument("image", type=Path, help="Input image path")
    ap.add_argument("--det-dir", type=Path, default=DEFAULT_DET_DIR)
    ap.add_argument("--rec-dir", type=Path, default=DEFAULT_REC_DIR)
    ap.add_argument("--dict-path", type=Path, default=DEFAULT_DICT)
    ap.add_argument("--use-gpu", action="store_true")
    ap.add_argument("--det-limit-side-len", type=int, default=None)
    ap.add_argument("--det-db-thresh", type=float, default=None)
    ap.add_argument("--det-db-box-thresh", type=float, default=None)
    ap.add_argument("--det-db-unclip-ratio", type=float, default=None)
    ap.add_argument("--crop-pad-ratio", type=float, default=None)
    ap.add_argument("--drop-score", type=float, default=0.0)
    ap.add_argument("--rec-batch-num", type=int, default=DEFAULT_REC_BATCH_NUM)
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--backend", type=str, choices=list(SUPPORTED_BACKENDS), default=DEFAULT_BACKEND, help="Inference backend: auto prefers ONNX when det/rec .onnx files exist")
    ap.add_argument("--enable-mkldnn", action="store_true")
    ap.add_argument("--ui-preset", action="store_true", help="2x upscale <1600px images, prevent >1280px downscale, widen DB unclip & pad line crops")
    ap.add_argument("--save-vis", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    det_db_thresh, det_db_box_thresh, cpu_threads = resolve_inference_params(args)
    det_limit_side_len, det_db_unclip_ratio = resolve_det_geometry_params(args)
    eff_backend, _, _ = resolve_backend(args.det_dir, args.rec_dir, backend=args.backend)
    im = imread_unicode(args.image)
    h, w = im.shape[:2]

    t0 = time.perf_counter()
    text_sys = build_text_system(
        det_dir=args.det_dir,
        rec_dir=args.rec_dir,
        dict_path=args.dict_path,
        use_gpu=args.use_gpu,
        det_limit_side_len=det_limit_side_len,
        det_db_thresh=det_db_thresh,
        det_db_box_thresh=det_db_box_thresh,
        drop_score=args.drop_score,
        rec_batch_num=args.rec_batch_num,
        cpu_threads=cpu_threads,
        enable_mkldnn=args.enable_mkldnn,
        det_db_unclip_ratio=det_db_unclip_ratio,
        backend=eff_backend,
    )
    items, time_dict = run_ocr(
        text_sys,
        im,
        ui_preset=args.ui_preset,
        rec_batch_num=args.rec_batch_num,
        use_gpu=args.use_gpu,
        crop_pad_ratio=args.crop_pad_ratio,
    )
    elapsed = time.perf_counter() - t0

    print(
        f"Image: {args.image} ({w}x{h}) | backend={eff_backend} | ui_preset={args.ui_preset} | "
        f"det_limit_side_len={det_limit_side_len} | db=({det_db_thresh},{det_db_box_thresh},unclip={det_db_unclip_ratio}) | "
        f"cpu_threads={cpu_threads} | rec_batch_num={args.rec_batch_num}"
    )
    print(
        f"Detected {len(items)} regions in {elapsed:.2f}s "
        f"(det={time_dict.get('det', 0):.2f}s, rec={time_dict.get('rec', 0):.2f}s, infer={time_dict.get('all', 0):.2f}s)"
    )
    print("-" * 72)
    for it in items:
        xs = [int(round(p[0])) for p in it["box"]]
        ys = [int(round(p[1])) for p in it["box"]]
        print(f"[{it['idx']:02d}] ({min(xs):4d},{min(ys):4d}..{max(xs):4d},{max(ys):4d}) conf={it['score']:.4f} | {it['text']}")

    if args.save_vis is not None:
        vis = draw_predictions(im, items)
        imwrite_unicode(args.save_vis, vis)
        print(f"\nSaved visualization -> {args.save_vis}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {args.json_out}")


if __name__ == "__main__":
    main()
