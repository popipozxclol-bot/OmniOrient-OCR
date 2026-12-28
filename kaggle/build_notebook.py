"""Build the reproducible Kaggle PP-OCRv5 fine-tuning & evaluation notebook."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import List, Tuple
import uuid
import warnings

try:
    import nbformat as nbf
except ModuleNotFoundError:
    nbf = None


_RUN_EVAL_PY = r'''import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

PADDLE_REPO = "/tmp/PaddleOCR"
if PADDLE_REPO not in sys.path:
    sys.path.insert(0, PADDLE_REPO)

import tools.infer.utility as infer_utility
from ppocr.metrics.det_metric import DetMetric
from tools.infer.predict_rec import TextRecognizer
from tools.infer.predict_system import TextSystem


def norm_ws(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)


def resolve_rec_image_shape(rec_dir, default="3, 48, 320"):
    if rec_dir:
        yml_path = Path(rec_dir) / "inference.yml"
        if yml_path.is_file():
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


def make_args(det_dir, rec_dir, dict_path):
    args = infer_utility.init_args().parse_args([])
    args.use_gpu = True
    args.use_angle_cls = False
    args.det_algorithm = "DB"
    args.det_limit_side_len = 960
    args.det_limit_type = "max"
    args.rec_algorithm = "SVTR_LCNet"
    args.rec_image_shape = resolve_rec_image_shape(rec_dir)
    args.rec_char_dict_path = str(dict_path)
    args.use_space_char = True
    args.rec_batch_num = 32
    args.drop_score = 0.0
    args.show_log = False
    if det_dir:
        args.det_model_dir = str(det_dir)
    if rec_dir:
        args.rec_model_dir = str(rec_dir)
    return args


def resolve_crop_parent_id(rel_path: str, id_to_bucket: dict) -> str:
    stem = Path(rel_path).stem
    stripped = re.sub(r"_L\d+$", "", stem)
    if stripped in id_to_bucket:
        return stripped
    return "_".join(stem.split("_")[:2])


def order_invariant_line_match(pred_lines, gt_lines):
    p_clean = [norm_ws(t) for t in pred_lines if norm_ws(t)]
    g_clean = [norm_ws(ln) for ln in gt_lines if norm_ws(ln)]
    candidates = []
    for gi, g in enumerate(g_clean):
        for pj, p in enumerate(p_clean):
            d = Levenshtein.distance(p, g)
            denom = max(len(p), len(g), 1)
            sim = max(0.0, 1.0 - d / denom)
            candidates.append((-sim, d, gi, pj))
    candidates.sort()

    used_g = set()
    used_p = set()
    edits = 0
    union_chars = 0
    for _neg_sim, d, gi, pj in candidates:
        if gi in used_g or pj in used_p:
            continue
        used_g.add(gi)
        used_p.add(pj)
        edits += d
        union_chars += max(len(g_clean[gi]), len(p_clean[pj]))

    for gi, g in enumerate(g_clean):
        if gi not in used_g:
            edits += len(g)
            union_chars += len(g)
    for pj, p in enumerate(p_clean):
        if pj not in used_p:
            edits += len(p)
            union_chars += len(p)

    gt_chars = max(1, sum(len(g) for g in g_clean))
    oi_sim = max(0.0, 1.0 - edits / max(union_chars, gt_chars, 1))
    return edits, gt_chars, oi_sim


def safe_polys(polys_iter):
    valid = []
    for pts in polys_iter:
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] == 2:
            valid.append(arr)
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--rec-dir", required=True)
    ap.add_argument("--max-crops", type=int, default=800)
    ap.add_argument("--max-eval", type=int, default=80)
    ap.add_argument("--max-det-eval", type=int, default=500)
    args_cli = ap.parse_args()

    dataset_root = Path(args_cli.dataset_root)
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_rows = [
        json.loads(line)
        for line in (dataset_root / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "val"
    ]
    rec_pairs = [
        ln.split("\t", 1)
        for ln in (dataset_root / "rec_val.txt").read_text(encoding="utf-8").splitlines()
        if "\t" in ln
    ]
    det_pairs = [
        ln.split("\t", 1)
        for ln in (dataset_root / "det_val.txt").read_text(encoding="utf-8").splitlines()
        if "\t" in ln
    ]

    # 1. Crop-level recognition eval
    rec = TextRecognizer(make_args(None, args_cli.rec_dir, dataset_root / "eslav_dict.txt"))
    subset = rec_pairs[: args_cli.max_crops]
    id_to_bucket = {r["id"]: r["orientation_bucket"] for r in val_rows}
    imgs, valid_pairs = [], []
    for rel, gt in subset:
        im = cv2.imread(str(dataset_root / rel))
        if im is not None:
            imgs.append(im)
            valid_pairs.append((rel, gt))
    if not valid_pairs:
        raise RuntimeError(f"0 readable crop images found under {dataset_root}")

    preds, _ = rec(imgs)
    by_bucket = defaultdict(lambda: {"n": 0, "exact": 0, "ce": 0, "cl": 0})
    for (rel, gt), (pred_txt, _score) in zip(valid_pairs, preds):
        pred_n, gt_n = norm_ws(pred_txt), norm_ws(gt)
        ce = Levenshtein.distance(pred_n, gt_n)
        cl = max(1, len(gt_n))
        is_exact = int(pred_n == gt_n)
        parent_id = resolve_crop_parent_id(rel, id_to_bucket)
        bucket = id_to_bucket.get(parent_id, "unknown")
        for key in (bucket, "overall"):
            st = by_bucket[key]
            st["n"] += 1
            st["exact"] += is_exact
            st["ce"] += ce
            st["cl"] += cl

    rec_summary = {
        k: {
            "count": v["n"],
            "acc": round(v["exact"] / max(1, v["n"]), 4),
            "cer": round(v["ce"] / max(1, v["cl"]), 4),
        }
        for k, v in sorted(by_bucket.items())
    }
    print(f"=== [{args_cli.tag}] Crop-Level Recognition ({len(valid_pairs)} crops) ===", flush=True)
    for k, m in rec_summary.items():
        print(f"  {k:20s}: acc={m['acc']:.4f} cer={m['cer']:.4f} (n={m['count']})", flush=True)
    (out_dir / f"rec_eval_{args_cli.tag}.json").write_text(json.dumps(rec_summary, indent=2), encoding="utf-8")

    # 2. End-to-end full-scene eval (backward-compatible + text_only/table + order-invariant line match)
    text_sys = TextSystem(make_args(args_cli.det_dir, args_cli.rec_dir, dataset_root / "eslav_dict.txt"))
    totals = defaultdict(
        lambda: {"count": 0, "ce": 0, "cl": 0, "sim": 0.0, "oi_ce": 0, "oi_cl": 0, "oi_sim": 0.0}
    )
    n_seen = 0
    for row in val_rows[: args_cli.max_eval]:
        im = cv2.imread(str(dataset_root / row["image_rel_path"]))
        if im is None:
            continue
        n_seen += 1
        _boxes, rec_res, _tm = text_sys(im)
        texts = [txt for txt, _score in rec_res] if rec_res else []
        pred_fwd = norm_ws("\n".join(texts))
        pred_rev = norm_ws("\n".join(reversed(texts)))
        gt = norm_ws(row["ground_truth"])
        ce = min(Levenshtein.distance(pred_fwd, gt), Levenshtein.distance(pred_rev, gt))
        cl = max(1, len(gt))
        sim = max(0.0, 1.0 - ce / max(len(pred_fwd), cl, 1))
        oi_ce, oi_cl, oi_sim = order_invariant_line_match(texts, row["ground_truth"].splitlines())
        task_key = "task:table" if row.get("task", "text") == "table" else "task:text_only"
        for k in ("overall", f"bucket:{row['orientation_bucket']}", f"source:{row['source_type']}", task_key):
            t = totals[k]
            t["count"] += 1
            t["ce"] += ce
            t["cl"] += cl
            t["sim"] += sim
            t["oi_ce"] += oi_ce
            t["oi_cl"] += oi_cl
            t["oi_sim"] += oi_sim
    if n_seen == 0:
        raise RuntimeError(f"0 readable full images found under {dataset_root}")

    e2e_summary = {
        k: {
            "count": t["count"],
            "cer": round(t["ce"] / max(1, t["cl"]), 4),
            "similarity": round(t["sim"] / max(1, t["count"]), 4),
            "oi_cer": round(t["oi_ce"] / max(1, t["oi_cl"]), 4),
            "oi_similarity": round(t["oi_sim"] / max(1, t["count"]), 4),
        }
        for k, t in sorted(totals.items())
    }
    print(f"=== [{args_cli.tag}] End-to-End OCR ({n_seen} full scenes, use_angle_cls=False) ===", flush=True)
    for k, m in e2e_summary.items():
        print(
            f"  {k:30s}: cer={m['cer']:.4f} sim={m['similarity']:.4f} | "
            f"oi_cer={m['oi_cer']:.4f} oi_sim={m['oi_similarity']:.4f} (n={m['count']})",
            flush=True,
        )
    (out_dir / f"e2e_eval_{args_cli.tag}.json").write_text(json.dumps(e2e_summary, indent=2), encoding="utf-8")

    # 3. Standalone DetMetric precision/recall/hmean evaluation on det_val.txt
    rel_to_row = {r["image_rel_path"]: r for r in val_rows}
    det_groups = defaultdict(DetMetric)
    det_counts = defaultdict(int)
    n_det_seen = 0
    for rel_path, label_json in det_pairs[: args_cli.max_det_eval]:
        im = cv2.imread(str(dataset_root / rel_path))
        if im is None:
            continue
        n_det_seen += 1
        dt_boxes, _elapse = text_sys.text_detector(im)
        pred_polys = safe_polys(dt_boxes) if (dt_boxes is not None and len(dt_boxes) > 0) else []
        gt_items = json.loads(label_json)
        gt_polys, gt_ignores = [], []
        for item in gt_items:
            pts = np.asarray(item["points"], dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
                gt_polys.append(pts)
                gt_ignores.append(item.get("transcription", "") in ("*", "###"))

        row = rel_to_row.get(rel_path)
        group_keys = ["overall"]
        if row is not None:
            task_key = "task:table" if row.get("task", "text") == "table" else "task:text_only"
            group_keys.extend([f"bucket:{row['orientation_bucket']}", f"source:{row['source_type']}", task_key])

        preds_arg = [{"points": pred_polys}]
        batch_arg = [None, None, [gt_polys], [gt_ignores]]
        for gk in group_keys:
            det_groups[gk](preds_arg, batch_arg)
            det_counts[gk] += 1

    if n_det_seen == 0:
        raise RuntimeError(f"0 readable det_val images found under {dataset_root}")

    det_summary = {}
    for gk in sorted(det_groups.keys()):
        m = det_groups[gk].get_metric()
        det_summary[gk] = {
            "count": det_counts[gk],
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "hmean": round(float(m["hmean"]), 4),
        }
    print(f"=== [{args_cli.tag}] Standalone DetMetric ({n_det_seen} scenes) ===", flush=True)
    for k, m in det_summary.items():
        print(
            f"  {k:30s}: P={m['precision']:.4f} R={m['recall']:.4f} Hmean={m['hmean']:.4f} (n={m['count']})",
            flush=True,
        )
    (out_dir / f"det_eval_{args_cli.tag}.json").write_text(json.dumps(det_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


CELLS = [
    (
        "markdown",
        "# OmniOrient-OCR (`PP-OCRv5` v3): End-to-End Arbitrary Orientation Fine-Tuning\n"
        "Fine-tunes **`PP-OCRv5_server_det`** (FP32 + `fix_nan=True` + BS probe) and **`eslav_PP-OCRv5_mobile_rec`** "
        "(AMP `O1`, `max_text_length=66` in `Global` & `NRTRHead`, `[3, 48, OMNI_REC_WIDTH]` wide-line resize defaulting to `768` / 96 CTC frames, light non-destructive `RecAug`, "
        "`PPLCNetV3` dynamic-width pooling patch, and VRAM/speed preflight probe) across 9 synthetic scenes and **both `0°` and `180°` upside-down crops without a line-flipper (`use_angle_cls=False`)**.\n\n"
        "Supports `OMNI_STAGE=all|rec|det` (for single- or 2-session 16k warm-start runs), `OMNI_REC_WIDTH` (default `768`), and `OMNI_SKIP_BASELINE=1`. "
        "Persists both exported inference models (`det_infer/`, `rec_infer/`, `omni_ocr_ppocrv5_weights.zip`) and lightweight resumable weights (`ckpt/{det,rec}_best.pdparams` + `.states`), and evaluates crop recognition, E2E (`text_only` vs `table` + order-invariant line matching), and standalone `DetMetric` precision/recall/hmean.",
    ),
    (
        "code",
        r"""import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SESSION_START = time.monotonic()
SESSION_BUDGET_SEC = 11.2 * 3600  # stay safely inside 12h Kaggle session / weekly 30h GPU quota

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["FLAGS_cudnn_exhaustive_search"] = "1"
os.environ["FLAGS_cudnn_batchnorm_spatial_persistent"] = "1"

def run(cmd: str) -> None:
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

_PAT_KEY = re.compile(r"(epoch:|cur metric|best metric|Save model|save model|Initialize|train dataloader|valid dataloader|load pretrain|Traceback|MemoryError|RuntimeError|Error|CRITICAL|Evaluation|eval model)", re.IGNORECASE)
_PAT_EPOCH = re.compile(r"global_step:\s*(\d+)")

def run_train(cmd: str, log_dir: Path, use_ddp: bool = True) -> None:
    shutil.rmtree(log_dir, ignore_errors=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"+ {cmd}", flush=True)
    wlog = log_dir / "workerlog.0"
    if not use_ddp:
        with open(wlog, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            assert proc.stdout is not None
            for raw_ln in proc.stdout:
                lf.write(raw_ln)
                ln = raw_ln.strip()
                if not ln:
                    continue
                m_ep = _PAT_EPOCH.search(ln)
                if (m_ep and (int(m_ep.group(1)) <= 100 or int(m_ep.group(1)) % 100 == 0)) or _PAT_KEY.search(ln):
                    print(ln, flush=True)
            proc.wait()
            if proc.returncode != 0:
                tail = wlog.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                print("=== workerlog.0 tail on error ===", flush=True)
                for ln in tail:
                    print(ln, flush=True)
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        return

    proc = subprocess.Popen(cmd, shell=True)
    offset = 0
    last_hb = time.monotonic()

    def _drain() -> None:
        nonlocal offset, last_hb
        if not wlog.exists():
            return
        with open(wlog, "r", encoding="utf-8", errors="replace") as rf:
            rf.seek(offset)
            chunk = rf.read()
            offset = rf.tell()
        if not chunk:
            return
        for raw_ln in chunk.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            m_ep = _PAT_EPOCH.search(ln)
            if m_ep:
                step = int(m_ep.group(1))
                if step <= 100 or step % 100 == 0:
                    print(ln, flush=True)
                    last_hb = time.monotonic()
            elif _PAT_KEY.search(ln):
                print(ln, flush=True)
                last_hb = time.monotonic()

    while proc.poll() is None:
        _drain()
        if time.monotonic() - last_hb > 60:
            print(f"[heartbeat] waiting on {log_dir.name} (offset={offset} bytes)", flush=True)
            last_hb = time.monotonic()
        time.sleep(10)
    _drain()
    if proc.returncode != 0:
        if wlog.exists():
            tail = wlog.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
            print("=== workerlog.0 tail on error ===", flush=True)
            for ln in tail:
                print(ln, flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)

run("nvidia-smi")

nv_out = subprocess.check_output("nvidia-smi", shell=True, text=True)
m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", nv_out)
cuda_ver = (int(m.group(1)), int(m.group(2))) if m else (12, 4)
paddle_idx = "https://www.paddlepaddle.org.cn/packages/stable/cu118/" if cuda_ver[0] < 12 else "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
print(f"Detected CUDA {cuda_ver[0]}.{cuda_ver[1]} -> using Paddle wheel index: {paddle_idx}")

run(f"pip install -q paddlepaddle-gpu==3.0.0 -i {paddle_idx}")

# Clone PaddleOCR into /tmp so /kaggle/working stays clean and lightweight for output upload
PADDLE_REPO = "/tmp/PaddleOCR"
if not os.path.exists(PADDLE_REPO):
    run(f"git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git {PADDLE_REPO}")

# Patch PPLCNetV3 training pooling so W=640/768 keeps 80/96 CTC frames (matching eval avg_pool2d([3, 2]) and supporting max_text_length=64)
lcnet_path = Path(PADDLE_REPO) / "ppocr" / "modeling" / "backbones" / "rec_lcnetv3.py"
lcnet_src = lcnet_path.read_text(encoding="utf-8")
_old_pool = "x = F.adaptive_avg_pool2d(x, [1, 40])"
_new_pool = "x = F.adaptive_avg_pool2d(x, [1, max(1, x.shape[3] // 2)])"
if _new_pool in lcnet_src:
    print("PPLCNetV3 dynamic width pooling already patched.")
elif _old_pool in lcnet_src:
    lcnet_path.write_text(lcnet_src.replace(_old_pool, _new_pool, 1), encoding="utf-8")
    print("Patched PPLCNetV3 training pooling -> [1, max(1, x.shape[3] // 2)] for wide lines / max_text_length=64.")
else:
    raise RuntimeError(f"Expected pooling call not found in {lcnet_path}")

run(f"pip install -q -r {PADDLE_REPO}/requirements.txt pyyaml rapidfuzz")

# Run DDP & CUDA checks inside subprocesses so the parent Jupyter kernel never holds lingering GPU0 VRAM
gpu_check = subprocess.check_output(
    [
        sys.executable,
        "-c",
        "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.device.cuda.device_count())",
    ],
    text=True,
).strip()
print("Paddle check:", gpu_check)
n_gpus = max(1, int(gpu_check.split()[-1]))
gpu_ids = ",".join(str(i) for i in range(n_gpus))

Path("/tmp/check_ddp.py").write_text(
    "import paddle.distributed as dist\ndist.init_parallel_env()\nprint('DDP rank OK:', dist.get_rank())\n",
    encoding="utf-8",
)
USE_DDP = False
if n_gpus > 1:
    ddp_res = subprocess.run(
        f"cd {PADDLE_REPO} && python -m paddle.distributed.launch --gpus='{gpu_ids}' /tmp/check_ddp.py",
        shell=True,
    )
    USE_DDP = (ddp_res.returncode == 0)
print("Multi-GPU DDP enabled:", USE_DDP, "| gpu_ids:", gpu_ids)
""",
    ),
    (
        "code",
        r"""import json
import pickle
import shutil
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2

DET_VARIANT = os.environ.get("OMNI_DET_VARIANT", "server").strip().lower()
if DET_VARIANT not in ("server", "mobile"):
    raise ValueError(f"Unsupported DET_VARIANT={DET_VARIANT!r}; expected 'server' or 'mobile'")
OMNI_STAGE = os.environ.get("OMNI_STAGE", "all").strip().lower()
if OMNI_STAGE not in ("all", "rec", "det"):
    raise ValueError(f"Unsupported OMNI_STAGE={OMNI_STAGE!r}; expected 'all', 'rec', or 'det'")
REC_WIDTH = max(320, int(os.environ.get("OMNI_REC_WIDTH", "768")))
SKIP_BASELINE = os.environ.get("OMNI_SKIP_BASELINE", "0") == "1"
print(f"Config: DET_VARIANT={DET_VARIANT} | OMNI_STAGE={OMNI_STAGE} | REC_WIDTH={REC_WIDTH} | SKIP_BASELINE={SKIP_BASELINE}", flush=True)

# Opt-in guard: set OMNI_REUSE_FROZEN_REC=1 (or flip True) ONLY when intentionally skipping Stage 1 rec training with an attached inference dataset
ALLOW_FROZEN_REC_REUSE = os.environ.get("OMNI_REUSE_FROZEN_REC", "0") == "1"

DET_WEIGHT_URLS = {
    "server": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_server_det_pretrained.pdparams",
    "mobile": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_mobile_det_pretrained.pdparams",
}
REC_WEIGHT_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/eslav_PP-OCRv5_mobile_rec_pretrained.pdparams"

run("df -h /tmp /kaggle/working")

det_matches = list(Path("/kaggle/input").rglob("det_train.txt"))
if not det_matches:
    raise FileNotFoundError("Could not find det_train.txt under /kaggle/input")

META_ROOT = det_matches[0].parent
print("Found metadata root:", META_ROOT)

# Locate where images/ actually resides (Kaggle auto-unpacks images_and_crops.tar into images_and_crops/)
val_img_matches = list(Path("/kaggle/input").rglob("images/val/val_00000.*"))
if not val_img_matches:
    val_img_matches = [p for p in Path("/kaggle/input").rglob("images/val/*") if p.is_file()]
if val_img_matches:
    MEDIA_ROOT = val_img_matches[0].parents[2]
    print("Found unpacked media root:", MEDIA_ROOT)
else:
    tar_path = META_ROOT / "images_and_crops.tar"
    if not tar_path.exists():
        raise FileNotFoundError(f"Could not find images/val/* or {tar_path} under /kaggle/input")
    MEDIA_ROOT = Path("/tmp/synth_20k_media")
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    run(f"tar -xf '{tar_path}' -C '{MEDIA_ROOT}'")

DATASET_ROOT = Path("/tmp/synth_20k")
if DATASET_ROOT.exists() or DATASET_ROOT.is_symlink():
    shutil.rmtree(DATASET_ROOT, ignore_errors=True)
DATASET_ROOT.mkdir(parents=True, exist_ok=True)

for required in ("det_train.txt", "det_val.txt", "rec_train.txt", "rec_val.txt", "eslav_dict.txt", "eval_manifest.jsonl"):
    src_f = META_ROOT / required
    if not src_f.exists():
        raise FileNotFoundError(f"Missing required dataset file: {src_f}")
    shutil.copyfile(src_f, DATASET_ROOT / required)

# Stage rec_images to local NVMe /tmp from OMNIPAK1 sequential binary pack (eliminates FUSE open() stalls)
rec_packs = list(Path("/kaggle/input").rglob("rec_pack.dat"))
if rec_packs:
    pak_path = rec_packs[0]
    print(f"Unpacking {pak_path} ({pak_path.stat().st_size / 1e6:.1f} MB) -> {DATASET_ROOT} ...", flush=True)
    (DATASET_ROOT / "rec_images" / "train").mkdir(parents=True, exist_ok=True)
    (DATASET_ROOT / "rec_images" / "val").mkdir(parents=True, exist_ok=True)
    t_p0 = time.monotonic()

    def _write_crop(item):
        rel, blob = item
        dst = DATASET_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as wf:
            wf.write(blob)

    with open(pak_path, "rb", buffering=32 * 1024 * 1024) as rf:
        magic = rf.read(8)
        assert magic == b"OMNIPAK1", f"Bad pack magic: {magic!r}"
        expected_count = struct.unpack("<I", rf.read(4))[0]
        batch = []
        unpacked = 0
        with ThreadPoolExecutor(max_workers=16) as pool:
            for _ in range(expected_count):
                nlen = struct.unpack("<H", rf.read(2))[0]
                rel = rf.read(nlen).decode("utf-8")
                dlen = struct.unpack("<I", rf.read(4))[0]
                blob = rf.read(dlen)
                batch.append((rel, blob))
                if len(batch) >= 8192:
                    list(pool.map(_write_crop, batch))
                    unpacked += len(batch)
                    batch.clear()
                    if unpacked % 65536 == 0:
                        print(f"  unpacked {unpacked}/{expected_count} crops in {time.monotonic() - t_p0:.1f}s", flush=True)
            if batch:
                list(pool.map(_write_crop, batch))
                unpacked += len(batch)
    print(f"Unpacked {unpacked} rec crops to NVMe in {time.monotonic() - t_p0:.1f}s", flush=True)
else:
    src_rec = MEDIA_ROOT / "rec_images"
    if not src_rec.exists():
        raise FileNotFoundError("Missing rec_images and rec_pack.dat")
    print("WARNING: rec_pack.dat not found; symlinking rec_images", flush=True)
    (DATASET_ROOT / "rec_images").symlink_to(src_rec)

# Stage full-scene images to local NVMe /tmp if FUSE rate is healthy
src_img_root = MEDIA_ROOT / "images"
if not src_img_root.exists():
    raise FileNotFoundError(f"Missing media subdir: {src_img_root}")
dst_img_root = DATASET_ROOT / "images"
(dst_img_root / "val").mkdir(parents=True, exist_ok=True)
(dst_img_root / "train").mkdir(parents=True, exist_ok=True)
t_i0 = time.monotonic()
val_files = [p for p in (src_img_root / "val").rglob("*") if p.is_file()]

def _copy_img(pair):
    pair[1].parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pair[0], pair[1])

with ThreadPoolExecutor(max_workers=32) as pool:
    list(pool.map(_copy_img, [(p, dst_img_root / p.relative_to(src_img_root)) for p in val_files]))
val_dt = max(0.05, time.monotonic() - t_i0)
val_rate = len(val_files) / val_dt
print(f"Staged {len(val_files)} val images in {val_dt:.1f}s ({val_rate:.0f} files/s)", flush=True)

if val_rate >= 15.0:
    train_files = [p for p in (src_img_root / "train").rglob("*") if p.is_file()]
    t_tr0 = time.monotonic()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        for _ in pool.map(_copy_img, [(p, dst_img_root / p.relative_to(src_img_root)) for p in train_files]):
            done_cnt += 1
            if done_cnt % 5000 == 0:
                print(f"  staged {done_cnt}/{len(train_files)} train images in {time.monotonic() - t_tr0:.1f}s", flush=True)
    print(f"Staged all {len(train_files)} train images to NVMe in {time.monotonic() - t_tr0:.1f}s", flush=True)
else:
    print(f"WARNING: FUSE rate {val_rate:.1f}/s slow; symlinking images/train", flush=True)
    shutil.rmtree(dst_img_root / "train", ignore_errors=True)
    (dst_img_root / "train").symlink_to(src_img_root / "train")

run("df -h /tmp /kaggle/working")
print("Active DATASET_ROOT:", DATASET_ROOT, "-> media:", MEDIA_ROOT)

for txt_name in ("det_train.txt", "det_val.txt", "rec_train.txt", "rec_val.txt"):
    lines = [ln for ln in (DATASET_ROOT / txt_name).read_text(encoding="utf-8").splitlines() if "\t" in ln]
    assert len(lines) > 0, f"{txt_name} is empty!"
    probe_idxs = sorted({0, min(1, len(lines) - 1), len(lines) // 2, len(lines) - 1})
    for pi in probe_idxs:
        rel_p = lines[pi].split("\t", 1)[0]
        full_p = DATASET_ROOT / rel_p
        im = cv2.imread(str(full_p))
        if im is None or im.size == 0:
            raise RuntimeError(f"Preflight failed reading {full_p} from {txt_name}")
print("Preflight image readability PASSED for det/rec train+val!")

def count_lines(p: Path) -> int:
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())

def rec_len_stats(p: Path) -> str:
    lens = [len(ln.split("\t", 1)[1]) for ln in p.read_text(encoding="utf-8").splitlines() if "\t" in ln]
    if not lens:
        return "n=0"
    gt25 = sum(1 for x in lens if x > 25)
    gt64 = sum(1 for x in lens if x > 64)
    return f"n={len(lens)}, max_len={max(lens)}, >25={gt25}, >64={gt64}"

print(
    f"det_train={count_lines(DATASET_ROOT / 'det_train.txt')}, det_val={count_lines(DATASET_ROOT / 'det_val.txt')} | "
    f"rec_train=({rec_len_stats(DATASET_ROOT / 'rec_train.txt')}), rec_val=({rec_len_stats(DATASET_ROOT / 'rec_val.txt')})"
)

WEIGHTS_DIR = Path("/tmp/pretrained")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
DET_PRETRAINED = WEIGHTS_DIR / f"PP-OCRv5_{DET_VARIANT}_det_pretrained.pdparams"
REC_PRETRAINED = WEIGHTS_DIR / "eslav_PP-OCRv5_mobile_rec_pretrained.pdparams"

OUT_DIR = Path("/kaggle/working/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REC_INFER_DIR = OUT_DIR / "rec_infer"
CKPT_DIR = OUT_DIR / "ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# Optional warm-start from previous run checkpoints if explicitly attached under /kaggle/input
warm_rec_hits = list(Path("/kaggle/input").rglob("rec_best.pdparams"))
WARM_START_REC = bool(warm_rec_hits)
if warm_rec_hits:
    REC_PRETRAINED = WEIGHTS_DIR / "warm_rec_best.pdparams"
    shutil.copy2(warm_rec_hits[0], REC_PRETRAINED)
    print(f"Warm-starting Stage 1 recognizer from attached checkpoint: {warm_rec_hits[0]}", flush=True)

warm_det_hits = list(Path("/kaggle/input").rglob("det_best.pdparams"))
WARM_START_DET = bool(warm_det_hits)
if warm_det_hits:
    DET_PRETRAINED = WEIGHTS_DIR / "warm_det_best.pdparams"
    shutil.copy2(warm_det_hits[0], DET_PRETRAINED)
    print(f"Warm-starting Stage 2 detector from attached checkpoint: {warm_det_hits[0]}", flush=True)

REUSE_V7_REC = False
ATTACHED_REC_INFER_DIR = Path("/tmp/attached_rec_infer")
rec_v7_hits = list(Path("/kaggle/input").rglob("rec_inference.pdiparams"))
rec_infer_hits = list(Path("/kaggle/input").rglob("rec_infer/inference.pdiparams"))

def _stage_rec_infer_files(hit_path: Path, dst_dir: Path) -> None:
    src_dir = hit_path.parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    is_prefixed = hit_path.name == "rec_inference.pdiparams"
    mapping = (
        (("rec_inference.json", "inference.json"), ("rec_inference.pdiparams", "inference.pdiparams"), ("rec_inference.yml", "inference.yml"))
        if is_prefixed
        else (("inference.json", "inference.json"), ("inference.pdiparams", "inference.pdiparams"), ("inference.yml", "inference.yml"))
    )
    for src_name, dst_name in mapping:
        src_p = src_dir / src_name
        if not src_p.exists():
            raise FileNotFoundError(f"Missing {src_p} in attached rec dataset")
        shutil.copy2(src_p, dst_dir / dst_name)
    for stat_name in ("rec_eval_baseline.json", "e2e_eval_baseline.json", "det_eval_baseline.json"):
        for cand_s in (src_dir / stat_name, src_dir.parent / stat_name):
            if cand_s.exists() and not (OUT_DIR / stat_name).exists():
                shutil.copy2(cand_s, OUT_DIR / stat_name)

attached_rec_hit = rec_v7_hits[0] if rec_v7_hits else (rec_infer_hits[0] if rec_infer_hits else None)
if OMNI_STAGE == "all" and ALLOW_FROZEN_REC_REUSE and attached_rec_hit is not None:
    _stage_rec_infer_files(attached_rec_hit, REC_INFER_DIR)
    REUSE_V7_REC = True
    print(
        f"Opt-in frozen recognizer staged ({(REC_INFER_DIR / 'inference.pdiparams').stat().st_size / 1e6:.2f} MB) "
        f"from {attached_rec_hit.parent} -> {REC_INFER_DIR}",
        flush=True,
    )
elif OMNI_STAGE == "det" and attached_rec_hit is not None:
    _stage_rec_infer_files(attached_rec_hit, ATTACHED_REC_INFER_DIR)
    print(
        f"Staged attached rec_infer for Stage 2 det eval ({(ATTACHED_REC_INFER_DIR / 'inference.pdiparams').stat().st_size / 1e6:.2f} MB) "
        f"from {attached_rec_hit.parent}",
        flush=True,
    )
elif attached_rec_hit is not None:
    print(f"Found {attached_rec_hit} in /kaggle/input, training Stage 1 rec (OMNI_STAGE={OMNI_STAGE}, ALLOW_FROZEN_REC_REUSE={ALLOW_FROZEN_REC_REUSE}).", flush=True)

dl_targets = []
if not DET_PRETRAINED.exists():
    dl_targets.append((DET_WEIGHT_URLS[DET_VARIANT], DET_PRETRAINED))
need_rec_weights = (OMNI_STAGE != "det") or not (ATTACHED_REC_INFER_DIR / "inference.pdiparams").exists()
if need_rec_weights and (not REUSE_V7_REC or not (OUT_DIR / "rec_eval_baseline.json").exists()) and not REC_PRETRAINED.exists():
    dl_targets.append((REC_WEIGHT_URL, REC_PRETRAINED))
for url, dst in dl_targets:
    print(f"Downloading {url} -> {dst.name} ...", flush=True)
    urllib.request.urlretrieve(url, dst)
if DET_PRETRAINED.exists():
    print(f"Ready DET pretrained: {DET_PRETRAINED} ({DET_PRETRAINED.stat().st_size / 1e6:.2f} MB)")
if not REUSE_V7_REC and REC_PRETRAINED.exists():
    print(f"Ready REC pretrained: {REC_PRETRAINED} ({REC_PRETRAINED.stat().st_size / 1e6:.2f} MB)")

MANIFEST_ROWS = [
    json.loads(line)
    for line in (DATASET_ROOT / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
VAL_ROWS = [r for r in MANIFEST_ROWS if r["split"] == "val"]
print(f"Loaded {len(VAL_ROWS)} val full-scene samples.")
""",
    ),
    (
        "code",
        f"""import yaml

OUT_DIR = Path("/kaggle/working/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CFG_DIR = Path("/tmp/configs")
CFG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Recognizer config (v3): max_text_length=66 (retains full 64-char labels + NRTR <bos>/<eos> tokens),
#    wide [3, 48, REC_WIDTH] SimpleDataSet (default 768 -> 96 CTC frames), light non-destructive RecAug, AMP O1
MAX_REC_LEN = 66
REC_IMG_SHAPE = [3, 48, REC_WIDTH]

base_rec_yml = Path(f"{{PADDLE_REPO}}/configs/rec/PP-OCRv5/multi_language/eslav_PP-OCRv5_mobile_rec.yml")
rec_cfg = yaml.safe_load(base_rec_yml.read_text(encoding="utf-8"))

REC_SAVE_DIR = Path("/tmp/rec_ckpt")
REC_INFER_DIR = OUT_DIR / "rec_infer"
BASE_REC_INFER_DIR = Path("/tmp/baseline_rec_infer")

rec_cfg["Global"]["epoch_num"] = 6
rec_cfg["Global"]["save_epoch_step"] = 2
rec_cfg["Global"]["eval_batch_step"] = [0, 1000]
rec_cfg["Global"]["print_batch_step"] = 20
rec_cfg["Global"]["cal_metric_during_train"] = False
rec_cfg["Global"]["use_amp"] = True
rec_cfg["Global"]["amp_level"] = "O1"
rec_cfg["Global"]["amp_dtype"] = "float16"
rec_cfg["Global"]["scale_loss"] = 1024.0
rec_cfg["Global"]["use_dynamic_loss_scaling"] = True
rec_cfg["Global"]["save_model_dir"] = str(REC_SAVE_DIR)
rec_cfg["Global"]["pretrained_model"] = str(REC_PRETRAINED)
rec_cfg["Global"]["character_dict_path"] = str(DATASET_ROOT / "eslav_dict.txt")
rec_cfg["Global"]["max_text_length"] = MAX_REC_LEN
rec_cfg["Global"]["use_space_char"] = True
rec_cfg["Global"]["d2s_train_image_shape"] = list(REC_IMG_SHAPE)
REC_BASE_LR = 0.00025 if WARM_START_REC else 0.0004
REC_WARMUP_EPOCH = 1.0 if WARM_START_REC else 0.5
rec_cfg["Optimizer"]["lr"]["learning_rate"] = REC_BASE_LR
rec_cfg["Optimizer"]["lr"]["warmup_epoch"] = REC_WARMUP_EPOCH

for _head_item in rec_cfg["Architecture"]["Head"]["head_list"]:
    if isinstance(_head_item, dict) and "NRTRHead" in _head_item:
        _head_item["NRTRHead"]["max_text_length"] = MAX_REC_LEN

rec_cfg["Train"]["dataset"] = {{
    "name": "SimpleDataSet",
    "data_dir": str(DATASET_ROOT),
    "label_file_list": [str(DATASET_ROOT / "rec_train.txt")],
    "transforms": [
        {{"DecodeImage": {{"img_mode": "BGR", "channel_first": False}}}},
        {{
            "RecAug": {{
                "tia_prob": 0.0,
                "crop_prob": 0.0,
                "reverse_prob": 0.15,
                "noise_prob": 0.2,
                "jitter_prob": 0.0,
                "blur_prob": 0.15,
                "hsv_aug_prob": 0.2,
            }}
        }},
        {{"MultiLabelEncode": {{"gtc_encode": "NRTRLabelEncode"}}}},
        {{"RecResizeImg": {{"image_shape": list(REC_IMG_SHAPE)}}}},
        {{"KeepKeys": {{"keep_keys": ["image", "label_ctc", "label_gtc", "length", "valid_ratio"]}}}},
    ],
}}
rec_cfg["Train"].pop("sampler", None)
rec_cfg["Train"]["loader"] = {{
    "shuffle": True,
    "batch_size_per_card": 32,
    "drop_last": True,
    "num_workers": 2,
}}

rec_cfg["Eval"]["dataset"]["data_dir"] = str(DATASET_ROOT)
rec_cfg["Eval"]["dataset"]["label_file_list"] = [str(DATASET_ROOT / "rec_val.txt")]
for _ev_op in rec_cfg["Eval"]["dataset"]["transforms"]:
    if isinstance(_ev_op, dict) and "RecResizeImg" in _ev_op:
        _ev_op["RecResizeImg"]["image_shape"] = list(REC_IMG_SHAPE)
rec_cfg["Eval"]["loader"]["batch_size_per_card"] = 32
rec_cfg["Eval"]["loader"]["num_workers"] = 2

custom_rec_yml = CFG_DIR / "eslav_rec_finetune.yml"
custom_rec_yml.write_text(yaml.safe_dump(rec_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

# 2. Detector config: FP32 (O1 float16 triggers DiceLoss NaN in PFHeadLocal/LKPAN) + Head.fix_nan=True
base_det_yml = Path(f"{{PADDLE_REPO}}/configs/det/PP-OCRv5/PP-OCRv5_{{DET_VARIANT}}_det.yml")
det_cfg = yaml.safe_load(base_det_yml.read_text(encoding="utf-8"))

DET_SAVE_DIR = Path("/tmp/det_ckpt")
DET_INFER_DIR = OUT_DIR / "det_infer"
BASE_DET_INFER_DIR = Path("/tmp/baseline_det_infer")

det_epochs = 6
det_cfg["Global"]["epoch_num"] = det_epochs
det_cfg["Global"]["save_epoch_step"] = 1
det_cfg["Global"]["eval_batch_step"] = [0, 2500]
det_cfg["Global"]["print_batch_step"] = 20
det_cfg["Global"]["cal_metric_during_train"] = False
det_cfg["Global"]["use_amp"] = False
for _amp_k in ("amp_level", "amp_dtype", "scale_loss", "use_dynamic_loss_scaling"):
    det_cfg["Global"].pop(_amp_k, None)
if isinstance(det_cfg.get("Architecture", {{}}).get("Head"), dict):
    det_cfg["Architecture"]["Head"]["fix_nan"] = True
det_cfg["Global"]["save_model_dir"] = str(DET_SAVE_DIR)
det_cfg["Global"]["pretrained_model"] = str(DET_PRETRAINED)
DET_BASE_LR = 0.0002 if WARM_START_DET else 0.0004
DET_WARMUP_EPOCH = 0.5
det_cfg["Optimizer"]["lr"]["learning_rate"] = DET_BASE_LR
det_cfg["Optimizer"]["lr"]["warmup_epoch"] = DET_WARMUP_EPOCH

# Keep YAML default total_epoch (500) on MakeBorderMap & MakeShrinkMap so shrink_ratio stays ~0.40-0.42.

det_cfg["Train"]["dataset"]["data_dir"] = str(DATASET_ROOT)
det_cfg["Train"]["dataset"]["label_file_list"] = [str(DATASET_ROOT / "det_train.txt")]
det_cfg["Train"]["loader"]["batch_size_per_card"] = 4 if DET_VARIANT == "server" else 8
det_cfg["Train"]["loader"]["num_workers"] = 4

det_cfg["Eval"]["dataset"]["data_dir"] = str(DATASET_ROOT)
det_cfg["Eval"]["dataset"]["label_file_list"] = [str(DATASET_ROOT / "det_val.txt")]
det_cfg["Eval"]["loader"]["num_workers"] = 2

custom_det_yml = CFG_DIR / "ppocrv5_det_finetune.yml"
custom_det_yml.write_text(yaml.safe_dump(det_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

has_baseline = SKIP_BASELINE or (
    (REUSE_V7_REC or OMNI_STAGE == "det")
    and (OUT_DIR / "rec_eval_baseline.json").exists()
    and (OUT_DIR / "e2e_eval_baseline.json").exists()
    and (OUT_DIR / "det_eval_baseline.json").exists()
)
if not has_baseline:
    if (ATTACHED_REC_INFER_DIR / "inference.pdiparams").exists() and OMNI_STAGE == "det":
        base_rec_eval_dir = ATTACHED_REC_INFER_DIR
    else:
        run(
            f"cd {{PADDLE_REPO}} && python tools/export_model.py -c {{custom_rec_yml}} "
            f"-o Global.use_amp=False Global.pretrained_model={{REC_PRETRAINED}} Global.save_inference_dir={{BASE_REC_INFER_DIR}}"
        )
        base_rec_eval_dir = BASE_REC_INFER_DIR
    run(
        f"cd {{PADDLE_REPO}} && python tools/export_model.py -c {{custom_det_yml}} "
        f"-o Global.use_amp=False Global.pretrained_model={{DET_PRETRAINED}} Global.save_inference_dir={{BASE_DET_INFER_DIR}}"
    )
else:
    print(f"Skipping baseline export (SKIP_BASELINE={{SKIP_BASELINE}}, REUSE_V7_REC={{REUSE_V7_REC}}).", flush=True)

# Standalone eval script executed in its own subprocess so GPU 0 memory is 100% freed after evaluation
EVAL_SCRIPT = Path("/tmp/run_eval.py")
EVAL_SCRIPT.write_text({repr(_RUN_EVAL_PY)}, encoding="utf-8")

if not has_baseline:
    run(
        f"python {{EVAL_SCRIPT}} --tag baseline --dataset-root {{DATASET_ROOT}} --out-dir {{OUT_DIR}} "
        f"--det-dir {{BASE_DET_INFER_DIR}} --rec-dir {{base_rec_eval_dir}}"
    )
elif (OUT_DIR / "rec_eval_baseline.json").exists():
    print("Baseline eval already staged:", (OUT_DIR / "rec_eval_baseline.json").read_text(encoding="utf-8"), flush=True)
else:
    print("Baseline eval skipped (OMNI_SKIP_BASELINE=1).", flush=True)
""",
    ),
    (
        "code",
        r"""# 1. Fine-tune eslav_PP-OCRv5_mobile_rec with fast VRAM/speed preflight probe (or opt-in reuse)
def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)

def persist_lightweight_ckpt(src_prefix: Path, ckpt_dir: Path, name_prefix: str) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pdparams_src = src_prefix.with_suffix(".pdparams")
    if not pdparams_src.exists():
        raise FileNotFoundError(f"Missing checkpoint weights: {pdparams_src}")
    pdparams_dst = ckpt_dir / f"{name_prefix}.pdparams"
    shutil.copy2(pdparams_src, pdparams_dst)
    info = {
        "source_prefix": str(src_prefix),
        "pdparams": pdparams_dst.name,
        "pdparams_mb": round(pdparams_dst.stat().st_size / 1e6, 2),
    }
    states_src = src_prefix.with_suffix(".states")
    if states_src.exists():
        states_dst = ckpt_dir / f"{name_prefix}.states"
        shutil.copy2(states_src, states_dst)
        info["states"] = states_dst.name
        try:
            st_obj = pickle.loads(states_src.read_bytes(), encoding="latin1")
            info["states_meta"] = _json_safe(st_obj)
        except Exception as exc:
            info["states_parse_error"] = str(exc)
    return info

CKPT_META = {}

if OMNI_STAGE == "det":
    print("OMNI_STAGE='det' -> skipping Stage 1 rec training.", flush=True)
    if not (ATTACHED_REC_INFER_DIR / "inference.pdiparams").exists() and not (BASE_REC_INFER_DIR / "inference.pdiparams").exists():
        run(
            f"cd {PADDLE_REPO} && python tools/export_model.py -c {custom_rec_yml} "
            f"-o Global.use_amp=False Global.pretrained_model={REC_PRETRAINED} Global.save_inference_dir={BASE_REC_INFER_DIR}"
        )
    chosen_rec_bs = None
    rec_epochs = 0
elif OMNI_STAGE == "all" and REUSE_V7_REC and (REC_INFER_DIR / "inference.pdiparams").exists():
    print("Opt-in frozen recognizer active -> skipping Stage 1 rec training.", flush=True)
    chosen_rec_bs = None
    rec_epochs = 0
else:
    REC_LOG_DIR = Path("/tmp/paddle_log_rec")
    REC_PROBE_DIR = Path("/tmp/paddle_log_rec_probe")
    REC_PROBE_CKPT = Path("/tmp/rec_probe_ckpt")
    REC_PROBE_TXT = Path("/tmp/rec_probe_train.txt")
    REC_PROBE_VAL = Path("/tmp/rec_probe_val.txt")

    rec_train_lines = [ln for ln in (DATASET_ROOT / "rec_train.txt").read_text(encoding="utf-8").splitlines() if "\t" in ln]
    rec_val_lines = [ln for ln in (DATASET_ROOT / "rec_val.txt").read_text(encoding="utf-8").splitlines() if "\t" in ln]
    REC_PROBE_VAL.write_text("\n".join(rec_val_lines[:128]) + "\n", encoding="utf-8")

    eff_gpus = n_gpus if USE_DDP else 1
    chosen_rec_bs = None
    chosen_rec_lr = None
    measured_rec_ips = None
    measured_rec_mem = None

    if WARM_START_REC:
        rec_candidates = (
            ((24, 0.00025), (16, 0.00018), (12, 0.00012))
            if REC_WIDTH >= 768
            else ((32, 0.00025), (24, 0.0002), (16, 0.00015))
        )
    else:
        rec_candidates = (
            ((24, 0.0004), (16, 0.0003), (12, 0.0002))
            if REC_WIDTH >= 768
            else ((32, 0.0004), (24, 0.0003), (16, 0.0002))
        )
    for cand_bs, cand_lr in rec_candidates:
        n_probe = min(len(rec_train_lines), max(cand_bs * eff_gpus, 24 * cand_bs * eff_gpus))
        REC_PROBE_TXT.write_text("\n".join(rec_train_lines[:n_probe]) + "\n", encoding="utf-8")
        probe_steps = max(1, n_probe // (cand_bs * eff_gpus))
        probe_cfg = yaml.safe_load(custom_rec_yml.read_text(encoding="utf-8"))
        shutil.rmtree(REC_PROBE_CKPT, ignore_errors=True)
        REC_PROBE_CKPT.mkdir(parents=True, exist_ok=True)
        probe_cfg["Global"]["epoch_num"] = 1
        probe_cfg["Global"]["save_epoch_step"] = 99
        probe_cfg["Global"]["eval_batch_step"] = [0, max(5, probe_steps - 2)]
        probe_cfg["Global"]["print_batch_step"] = 5
        probe_cfg["Global"]["save_model_dir"] = str(REC_PROBE_CKPT)
        probe_cfg["Train"]["dataset"]["label_file_list"] = [str(REC_PROBE_TXT)]
        probe_cfg["Eval"]["dataset"]["label_file_list"] = [str(REC_PROBE_VAL)]
        probe_cfg["Train"]["loader"]["batch_size_per_card"] = cand_bs
        probe_cfg["Train"]["loader"]["drop_last"] = len(rec_train_lines) >= cand_bs * eff_gpus
        probe_cfg["Train"]["loader"]["num_workers"] = 2
        probe_cfg["Eval"]["loader"]["batch_size_per_card"] = cand_bs
        probe_cfg["Optimizer"]["lr"]["learning_rate"] = cand_lr
        probe_cfg["Optimizer"]["lr"]["warmup_epoch"] = 0
        probe_yml = CFG_DIR / "eslav_rec_probe.yml"
        probe_yml.write_text(yaml.safe_dump(probe_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[rec probe] Testing AMP O1 {REC_IMG_SHAPE} batch_size_per_card={cand_bs}, lr={cand_lr} ...", flush=True)
        try:
            if USE_DDP:
                run_train(
                    f"cd {PADDLE_REPO} && python -m paddle.distributed.launch --gpus='{gpu_ids}' --log_dir={REC_PROBE_DIR} tools/train.py -c {probe_yml}",
                    REC_PROBE_DIR,
                    use_ddp=True,
                )
            else:
                run_train(
                    f"cd {PADDLE_REPO} && python tools/train.py -c {probe_yml} -o Global.distributed=False",
                    REC_PROBE_DIR,
                    use_ddp=False,
                )
        except subprocess.CalledProcessError as exc:
            print(f"[rec probe] FAILED for bs={cand_bs}: {exc}", flush=True)
            continue

        chosen_rec_bs = cand_bs
        chosen_rec_lr = cand_lr
        wlog_p = REC_PROBE_DIR / "workerlog.0"
        if wlog_p.exists():
            log_txt = wlog_p.read_text(encoding="utf-8", errors="replace")
            ips_vals = [float(m.group(1)) for m in re.finditer(r"ips:\s*([\d.]+)\s*samples/s", log_txt)]
            if ips_vals:
                measured_rec_ips = sum(ips_vals[1:]) / len(ips_vals[1:]) if len(ips_vals) > 1 else ips_vals[-1]
            mem_vals = [int(m.group(1)) for m in re.finditer(r"max_mem_reserved:\s*(\d+)\s*MB", log_txt)]
            if mem_vals:
                measured_rec_mem = max(mem_vals)
        break

    shutil.rmtree(REC_PROBE_CKPT, ignore_errors=True)
    if chosen_rec_bs is None:
        raise RuntimeError("All AMP O1 recognizer batch_size candidates failed in preflight probe!")

    rec_steps_per_epoch = max(1, len(rec_train_lines) // (chosen_rec_bs * eff_gpus))
    rem_all = max(3.5 * 3600, (SESSION_START + SESSION_BUDGET_SEC) - time.monotonic() - 1800)
    rec_budget_sec = rem_all if OMNI_STAGE == "rec" else min(5.4 * 3600, rem_all * 0.55)
    if measured_rec_ips and measured_rec_ips > 0:
        est_rec_epoch_sec = len(rec_train_lines) / (measured_rec_ips * eff_gpus)
        rec_epochs = max(3, min(6, int(rec_budget_sec // est_rec_epoch_sec)))
    else:
        est_rec_epoch_sec = 0.0
        rec_epochs = 6

    print(
        f"[rec config] Selected AMP O1 bs_per_card={chosen_rec_bs} (eff_bs={chosen_rec_bs * eff_gpus}), "
        f"lr={chosen_rec_lr}, measured_ips={measured_rec_ips}, peak_mem_mb={measured_rec_mem}, "
        f"est_epoch={est_rec_epoch_sec / 60:.1f} min, rec_epochs={rec_epochs}",
        flush=True,
    )

    rec_cfg = yaml.safe_load(custom_rec_yml.read_text(encoding="utf-8"))
    rec_cfg["Global"]["epoch_num"] = rec_epochs
    rec_cfg["Global"]["save_epoch_step"] = 2
    rec_cfg["Global"]["eval_batch_step"] = [0, max(500, rec_steps_per_epoch // 2)]
    rec_cfg["Train"]["loader"]["batch_size_per_card"] = chosen_rec_bs
    rec_cfg["Eval"]["loader"]["batch_size_per_card"] = chosen_rec_bs
    rec_cfg["Optimizer"]["lr"]["learning_rate"] = chosen_rec_lr
    rec_cfg["Optimizer"]["lr"]["warmup_epoch"] = REC_WARMUP_EPOCH
    custom_rec_yml.write_text(yaml.safe_dump(rec_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    if USE_DDP:
        run_train(
            f"cd {PADDLE_REPO} && python -m paddle.distributed.launch --gpus='{gpu_ids}' --log_dir={REC_LOG_DIR} tools/train.py -c {custom_rec_yml}",
            REC_LOG_DIR,
            use_ddp=True,
        )
    else:
        run_train(
            f"cd {PADDLE_REPO} && python tools/train.py -c {custom_rec_yml} -o Global.distributed=False",
            REC_LOG_DIR,
            use_ddp=False,
        )

    best_rec_ckpt = REC_SAVE_DIR / "best_accuracy"
    if not (best_rec_ckpt.with_suffix(".pdparams")).exists():
        best_rec_ckpt = REC_SAVE_DIR / "latest"

    run(
        f"cd {PADDLE_REPO} && python tools/export_model.py -c {custom_rec_yml} "
        f"-o Global.use_amp=False Global.pretrained_model={best_rec_ckpt} Global.save_inference_dir={REC_INFER_DIR}"
    )
    CKPT_META["rec"] = persist_lightweight_ckpt(best_rec_ckpt, CKPT_DIR, "rec_best")
    CKPT_META["rec"]["bs_per_card"] = chosen_rec_bs
    CKPT_META["rec"]["epochs"] = rec_epochs
    CKPT_META["rec"]["max_text_length"] = MAX_REC_LEN
    CKPT_META["rec"]["image_shape"] = REC_IMG_SHAPE
    (CKPT_DIR / "ckpt_meta.json").write_text(json.dumps(CKPT_META, indent=2), encoding="utf-8")
    print("Exported fine-tuned recognizer ->", REC_INFER_DIR, "| ckpt:", CKPT_META["rec"])
""",
    ),
    (
        "code",
        r"""# 2. Fine-tune PP-OCRv5_server_det in FP32 with an automatic BS/speed preflight probe
if OMNI_STAGE == "rec":
    print("OMNI_STAGE='rec' -> skipping Stage 2 det training.", flush=True)
else:
    DET_LOG_DIR = Path("/tmp/paddle_log_det")
    DET_PROBE_DIR = Path("/tmp/paddle_log_det_probe")
    DET_PROBE_CKPT = Path("/tmp/det_probe_ckpt")
    DET_PROBE_TXT = Path("/tmp/det_probe_train.txt")
    DET_PROBE_VAL = Path("/tmp/det_probe_val.txt")

    det_train_lines = [ln for ln in (DATASET_ROOT / "det_train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    det_val_lines = [ln for ln in (DATASET_ROOT / "det_val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    DET_PROBE_TXT.write_text("\n".join(det_train_lines[:(64 if DET_VARIANT == "mobile" else 48)]) + "\n", encoding="utf-8")
    DET_PROBE_VAL.write_text("\n".join(det_val_lines[::25]) + "\n", encoding="utf-8")

    eff_gpus = n_gpus if USE_DDP else 1
    chosen_bs = None
    chosen_lr = None
    measured_ips = None
    measured_det_mem = None

    if DET_VARIANT == "mobile":
        det_candidates = (
            ((16, 0.0004), (8, 0.00025), (4, 0.00015))
            if WARM_START_DET
            else ((16, 0.0008), (8, 0.0005), (4, 0.0003))
        )
    else:
        det_candidates = (
            ((4, 0.0002), (2, 0.00012), (1, 0.00008))
            if WARM_START_DET
            else ((4, 0.0004), (2, 0.0002), (1, 0.0001))
        )
    for cand_bs, cand_lr in det_candidates:
        probe_cfg = yaml.safe_load(custom_det_yml.read_text(encoding="utf-8"))
        shutil.rmtree(DET_PROBE_CKPT, ignore_errors=True)
        DET_PROBE_CKPT.mkdir(parents=True, exist_ok=True)
        probe_cfg["Global"]["epoch_num"] = 1
        probe_cfg["Global"]["save_epoch_step"] = 99
        probe_cfg["Global"]["eval_batch_step"] = [0, 6]
        probe_cfg["Global"]["print_batch_step"] = 2
        probe_cfg["Global"]["save_model_dir"] = str(DET_PROBE_CKPT)
        probe_cfg["Train"]["dataset"]["label_file_list"] = [str(DET_PROBE_TXT)]
        probe_cfg["Eval"]["dataset"]["label_file_list"] = [str(DET_PROBE_VAL)]
        probe_cfg["Train"]["loader"]["batch_size_per_card"] = cand_bs
        probe_cfg["Train"]["loader"]["num_workers"] = 2
        probe_cfg["Optimizer"]["lr"]["learning_rate"] = cand_lr
        probe_cfg["Optimizer"]["lr"]["warmup_epoch"] = 0
        probe_yml = CFG_DIR / "ppocrv5_det_probe.yml"
        probe_yml.write_text(yaml.safe_dump(probe_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[det probe] Testing FP32 batch_size_per_card={cand_bs}, lr={cand_lr} ...", flush=True)
        try:
            if USE_DDP:
                run_train(
                    f"cd {PADDLE_REPO} && python -m paddle.distributed.launch --gpus='{gpu_ids}' --log_dir={DET_PROBE_DIR} tools/train.py -c {probe_yml}",
                    DET_PROBE_DIR,
                    use_ddp=True,
                )
            else:
                run_train(
                    f"cd {PADDLE_REPO} && python tools/train.py -c {probe_yml} -o Global.distributed=False",
                    DET_PROBE_DIR,
                    use_ddp=False,
                )
        except subprocess.CalledProcessError as exc:
            print(f"[det probe] FAILED for bs={cand_bs}: {exc}", flush=True)
            continue

        chosen_bs = cand_bs
        chosen_lr = cand_lr
        wlog_p = DET_PROBE_DIR / "workerlog.0"
        if wlog_p.exists():
            log_txt = wlog_p.read_text(encoding="utf-8", errors="replace")
            ips_vals = [float(m.group(1)) for m in re.finditer(r"ips:\s*([\d.]+)\s*samples/s", log_txt)]
            if ips_vals:
                measured_ips = sum(ips_vals[1:]) / len(ips_vals[1:]) if len(ips_vals) > 1 else ips_vals[-1]
            mem_vals = [int(m.group(1)) for m in re.finditer(r"max_mem_reserved:\s*(\d+)\s*MB", log_txt)]
            if mem_vals:
                measured_det_mem = max(mem_vals)
        break

    shutil.rmtree(DET_PROBE_CKPT, ignore_errors=True)
    if chosen_bs is None:
        raise RuntimeError("All FP32 detector batch_size candidates failed in preflight probe!")

    steps_per_epoch = max(1, len(det_train_lines) // (chosen_bs * eff_gpus))
    det_budget_sec = max(1.5 * 3600, min(6.5 * 3600, (SESSION_START + SESSION_BUDGET_SEC) - time.monotonic() - 1800))
    if measured_ips and measured_ips > 0:
        est_epoch_sec = len(det_train_lines) / (measured_ips * eff_gpus)
        det_epochs = max(2, min(6, int(det_budget_sec // est_epoch_sec)))
    else:
        est_epoch_sec = 0.0
        det_epochs = 6

    print(
        f"[det config] Selected FP32 bs_per_card={chosen_bs} (eff_bs={chosen_bs * eff_gpus}), "
        f"lr={chosen_lr}, measured_ips={measured_ips}, peak_mem_mb={measured_det_mem}, "
        f"est_epoch={est_epoch_sec/60:.1f} min, det_budget={det_budget_sec/3600:.2f}h, det_epochs={det_epochs}",
        flush=True,
    )

    det_cfg = yaml.safe_load(custom_det_yml.read_text(encoding="utf-8"))
    det_cfg["Global"]["epoch_num"] = det_epochs
    det_cfg["Global"]["save_epoch_step"] = 1
    det_cfg["Global"]["eval_batch_step"] = [0, steps_per_epoch]
    det_cfg["Train"]["loader"]["batch_size_per_card"] = chosen_bs
    det_cfg["Optimizer"]["lr"]["learning_rate"] = chosen_lr
    det_cfg["Optimizer"]["lr"]["warmup_epoch"] = DET_WARMUP_EPOCH
    custom_det_yml.write_text(yaml.safe_dump(det_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    if USE_DDP:
        run_train(
            f"cd {PADDLE_REPO} && python -m paddle.distributed.launch --gpus='{gpu_ids}' --log_dir={DET_LOG_DIR} tools/train.py -c {custom_det_yml}",
            DET_LOG_DIR,
            use_ddp=True,
        )
    else:
        run_train(
            f"cd {PADDLE_REPO} && python tools/train.py -c {custom_det_yml} -o Global.distributed=False",
            DET_LOG_DIR,
            use_ddp=False,
        )

    best_det_ckpt = DET_SAVE_DIR / "best_accuracy"
    if not (best_det_ckpt.with_suffix(".pdparams")).exists():
        best_det_ckpt = DET_SAVE_DIR / "latest"

    run(
        f"cd {PADDLE_REPO} && python tools/export_model.py -c {custom_det_yml} "
        f"-o Global.use_amp=False Global.pretrained_model={best_det_ckpt} Global.save_inference_dir={DET_INFER_DIR}"
    )
    CKPT_META["det"] = persist_lightweight_ckpt(best_det_ckpt, CKPT_DIR, "det_best")
    CKPT_META["det"]["bs_per_card"] = chosen_bs
    CKPT_META["det"]["epochs"] = det_epochs
    (CKPT_DIR / "ckpt_meta.json").write_text(json.dumps(CKPT_META, indent=2), encoding="utf-8")
    print("Exported fine-tuned detector ->", DET_INFER_DIR, "| ckpt:", CKPT_META["det"])
""",
    ),
    (
        "code",
        r"""# 3. Evaluate fine-tuned detector + recognizer (use_angle_cls=False) and bundle compact weights
eval_det_dir = DET_INFER_DIR if (DET_INFER_DIR / "inference.pdiparams").exists() else BASE_DET_INFER_DIR
if not (eval_det_dir / "inference.pdiparams").exists():
    run(
        f"cd {PADDLE_REPO} && python tools/export_model.py -c {custom_det_yml} "
        f"-o Global.use_amp=False Global.pretrained_model={DET_PRETRAINED} Global.save_inference_dir={BASE_DET_INFER_DIR}"
    )
    eval_det_dir = BASE_DET_INFER_DIR

if (REC_INFER_DIR / "inference.pdiparams").exists():
    eval_rec_dir = REC_INFER_DIR
elif (ATTACHED_REC_INFER_DIR / "inference.pdiparams").exists():
    eval_rec_dir = ATTACHED_REC_INFER_DIR
elif (BASE_REC_INFER_DIR / "inference.pdiparams").exists():
    eval_rec_dir = BASE_REC_INFER_DIR
else:
    run(
        f"cd {PADDLE_REPO} && python tools/export_model.py -c {custom_rec_yml} "
        f"-o Global.use_amp=False Global.pretrained_model={REC_PRETRAINED} Global.save_inference_dir={BASE_REC_INFER_DIR}"
    )
    eval_rec_dir = BASE_REC_INFER_DIR

run(
    f"python {EVAL_SCRIPT} --tag finetuned --dataset-root {DATASET_ROOT} --out-dir {OUT_DIR} "
    f"--det-dir {eval_det_dir} --rec-dir {eval_rec_dir}"
)

def _read_opt_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

baseline_rec = _read_opt_json(OUT_DIR / "rec_eval_baseline.json")
finetuned_rec = json.loads((OUT_DIR / "rec_eval_finetuned.json").read_text(encoding="utf-8"))
baseline_e2e = _read_opt_json(OUT_DIR / "e2e_eval_baseline.json")
finetuned_e2e = json.loads((OUT_DIR / "e2e_eval_finetuned.json").read_text(encoding="utf-8"))
baseline_det = _read_opt_json(OUT_DIR / "det_eval_baseline.json")
finetuned_det = json.loads((OUT_DIR / "det_eval_finetuned.json").read_text(encoding="utf-8"))

print("\n=== Summary Comparison: Upside-Down, Text-Only/Table, Order-Invariant & DetMetric ===")
for key in ("overall", "upside_down_180", "upright_0", "arbitrary_angle"):
    b = baseline_rec.get(key, {})
    f = finetuned_rec.get(key, {})
    if b and f:
        print(f"[REC {key:16s}] acc: {b['acc']:.4f} -> {f['acc']:.4f} | cer: {b['cer']:.4f} -> {f['cer']:.4f}")
    elif f:
        print(f"[REC {key:16s}] acc={f['acc']:.4f} | cer={f['cer']:.4f}")

for key in ("overall", "task:text_only", "task:table", "bucket:upside_down_180", "bucket:arbitrary_angle", "source:game_3d_shapes"):
    b = baseline_e2e.get(key, {})
    f = finetuned_e2e.get(key, {})
    f_oi_c = f.get("oi_cer", f["cer"]) if f else 0.0
    f_oi_s = f.get("oi_similarity", f["similarity"]) if f else 0.0
    if b and f:
        b_oi_c = b.get("oi_cer", b["cer"])
        b_oi_s = b.get("oi_similarity", b["similarity"])
        print(
            f"[E2E {key:24s}] cer: {b['cer']:.4f} -> {f['cer']:.4f} | sim: {b['similarity']:.4f} -> {f['similarity']:.4f} | "
            f"oi_cer: {b_oi_c:.4f} -> {f_oi_c:.4f} | oi_sim: {b_oi_s:.4f} -> {f_oi_s:.4f}"
        )
    elif f:
        print(
            f"[E2E {key:24s}] cer={f['cer']:.4f} sim={f['similarity']:.4f} | "
            f"oi_cer={f_oi_c:.4f} oi_sim={f_oi_s:.4f}"
        )

for key in ("overall", "task:text_only", "task:table", "bucket:upside_down_180", "bucket:arbitrary_angle", "source:game_3d_shapes"):
    f = finetuned_det.get(key, {})
    b = baseline_det.get(key, {})
    if b and f:
        print(
            f"[DET {key:24s}] P: {b['precision']:.4f} -> {f['precision']:.4f} | "
            f"R: {b['recall']:.4f} -> {f['recall']:.4f} | H: {b['hmean']:.4f} -> {f['hmean']:.4f}"
        )
    elif f:
        print(f"[DET {key:24s}] P={f['precision']:.4f} R={f['recall']:.4f} H={f['hmean']:.4f}")

def dir_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0

det_mb = dir_mb(DET_INFER_DIR)
rec_mb = dir_mb(REC_INFER_DIR)
ckpt_mb = dir_mb(CKPT_DIR)
print(f"\nInference footprint: det={det_mb:.2f} MB + rec={rec_mb:.2f} MB = {det_mb + rec_mb:.2f} MB | ckpt={ckpt_mb:.2f} MB")

bundle_dir = Path("/tmp/omni_ocr_ppocrv5_bundle")
shutil.rmtree(bundle_dir, ignore_errors=True)
bundle_dir.mkdir(parents=True, exist_ok=True)
if (DET_INFER_DIR / "inference.pdiparams").exists():
    shutil.copytree(DET_INFER_DIR, bundle_dir / "det")
if (REC_INFER_DIR / "inference.pdiparams").exists():
    shutil.copytree(REC_INFER_DIR, bundle_dir / "rec")
elif OMNI_STAGE == "det" and (ATTACHED_REC_INFER_DIR / "inference.pdiparams").exists():
    shutil.copytree(ATTACHED_REC_INFER_DIR, bundle_dir / "rec")
elif OMNI_STAGE == "det" and (BASE_REC_INFER_DIR / "inference.pdiparams").exists():
    shutil.copytree(BASE_REC_INFER_DIR, bundle_dir / "rec")

# Export ONNX inference models (CPU-ready det.onnx / rec.onnx) in an isolated Python 3.11 uv venv
try:
    run(f"{sys.executable} -m pip install -q uv")
    p2o_venv = Path("/tmp/p2o_env")
    run(f"uv venv {p2o_venv} --python 3.11")
    p2o_py = str(p2o_venv / "bin" / "python")
    p2o_bin = str(p2o_venv / "bin" / "paddle2onnx")
    run(f"uv pip install --python {p2o_py} setuptools 'paddlepaddle>=3.0.0' 'paddle2onnx>=2.0.0' 'onnxruntime>=1.18.0' onnx")

    export_jobs = []
    if (bundle_dir / "det" / "inference.json").exists():
        export_jobs.append(("det", bundle_dir / "det", "det.onnx", [1, 3, 736, 1280]))
    if (bundle_dir / "rec" / "inference.json").exists():
        export_jobs.append(("rec", bundle_dir / "rec", "rec.onnx", [1, 3, 48, 320]))

    for kind_name, mdir, out_name, dummy_shape in export_jobs:
        out_onnx = mdir / out_name
        exported_ok = False
        last_err = ""
        for opset in ("14", "16"):
            res = subprocess.run(
                [
                    p2o_bin,
                    "--model_dir", str(mdir),
                    "--model_filename", "inference.json",
                    "--params_filename", "inference.pdiparams",
                    "--save_file", str(out_onnx),
                    "--opset_version", opset,
                    "--enable_onnx_checker", "True",
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and out_onnx.exists():
                exported_ok = True
                break
            last_err = res.stderr[-400:]
        if exported_ok:
            verify_code = (
                f"import numpy as np, onnxruntime as ort; "
                f"s=ort.InferenceSession({str(out_onnx)!r}, providers=['CPUExecutionProvider']); "
                f"inp=s.get_inputs()[0]; "
                f"y=s.run(None, {{inp.name: np.zeros({dummy_shape!r}, dtype=np.float32)}}); "
                f"print('ONNX verified', {out_name!r}, [a.shape for a in y])"
            )
            subprocess.check_call([p2o_py, "-c", verify_code])
            if kind_name == "det" and DET_INFER_DIR.exists():
                shutil.copy2(out_onnx, DET_INFER_DIR / out_name)
            elif kind_name == "rec" and REC_INFER_DIR.exists():
                shutil.copy2(out_onnx, REC_INFER_DIR / out_name)
        else:
            print(f"WARNING: paddle2onnx skipped/failed for {kind_name}: {last_err}", flush=True)
except Exception as onnx_exc:
    print(f"WARNING: ONNX export skipped due to error: {onnx_exc}", flush=True)

zip_path = shutil.make_archive(str(OUT_DIR / "omni_ocr_ppocrv5_weights"), "zip", root_dir=bundle_dir)
print("Packaged weights archive:", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.2f} MB)")
""",
    ),
]


def _validate_python_source(src: str, label: str) -> None:
    """Parse Python source and reject any SyntaxError or SyntaxWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        ast.parse(src, filename=label)
    syntax_warns = [w for w in caught if issubclass(w.category, SyntaxWarning)]
    if syntax_warns:
        msgs = "; ".join(f"{w.filename}:{w.lineno}: {w.message}" for w in syntax_warns)
        raise SyntaxError(f"SyntaxWarning in {label}: {msgs}")


def _to_nb_lines(src: str) -> list[str]:
    return src.splitlines(keepends=True)


def _configured_cells(
    default_stage: str = "all",
    rec_width: int = 768,
    skip_baseline: bool = False,
    det_variant: str = "server",
) -> List[Tuple[str, str]]:
    """Return notebook cells with requested stage/width/baseline/variant defaults injected."""
    if default_stage not in ("all", "rec", "det"):
        raise ValueError(f"Unsupported default_stage={default_stage!r}")
    if det_variant not in ("server", "mobile"):
        raise ValueError(f"Unsupported det_variant={det_variant!r}")
    if rec_width < 320:
        raise ValueError(f"rec_width must be >= 320, got {rec_width}")

    configured: List[Tuple[str, str]] = []
    replaced_variant = False
    replaced_stage = False
    replaced_width = False
    replaced_skip = False
    skip_default = "1" if skip_baseline else "0"
    for kind, src in CELLS:
        if kind == "code" and 'os.environ.get("OMNI_STAGE", "all")' in src:
            src = src.replace(
                'os.environ.get("OMNI_DET_VARIANT", "server")',
                f'os.environ.get("OMNI_DET_VARIANT", "{det_variant}")',
                1,
            )
            src = src.replace(
                'os.environ.get("OMNI_STAGE", "all")',
                f'os.environ.get("OMNI_STAGE", "{default_stage}")',
                1,
            )
            src = src.replace(
                'os.environ.get("OMNI_REC_WIDTH", "768")',
                f'os.environ.get("OMNI_REC_WIDTH", "{int(rec_width)}")',
                1,
            )
            src = src.replace(
                'os.environ.get("OMNI_SKIP_BASELINE", "0")',
                f'os.environ.get("OMNI_SKIP_BASELINE", "{skip_default}")',
                1,
            )
            replaced_variant = True
            replaced_stage = True
            replaced_width = True
            replaced_skip = True
        configured.append((kind, src))

    if not (replaced_variant and replaced_stage and replaced_width and replaced_skip):
        raise RuntimeError("Failed to inject OMNI_DET_VARIANT/OMNI_STAGE/OMNI_REC_WIDTH/OMNI_SKIP_BASELINE defaults into CELLS")
    return configured


def build_notebook(
    out_path: Path,
    default_stage: str = "all",
    rec_width: int = 768,
    skip_baseline: bool = False,
    det_variant: str = "server",
) -> None:
    _validate_python_source(_RUN_EVAL_PY, "<embedded:/tmp/run_eval.py>")
    configured_cells = _configured_cells(
        default_stage=default_stage,
        rec_width=rec_width,
        skip_baseline=skip_baseline,
        det_variant=det_variant,
    )
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if nbf is not None:
        nb = nbf.v4.new_notebook()
        cells = []
        for idx, (kind, src) in enumerate(configured_cells):
            if kind == "markdown":
                cells.append(nbf.v4.new_markdown_cell(src))
            else:
                _validate_python_source(src, f"<cell:{idx}>")
                cells.append(nbf.v4.new_code_cell(src))
        nb["cells"] = cells
        nb["metadata"] = metadata
        nbf.write(nb, out_path)
    else:
        cells = []
        for idx, (kind, src) in enumerate(configured_cells):
            cell_id = uuid.uuid4().hex[:8]
            if kind == "markdown":
                cells.append({"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": _to_nb_lines(src)})
            else:
                _validate_python_source(src, f"<cell:{idx}>")
                cells.append(
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "id": cell_id,
                        "metadata": {},
                        "outputs": [],
                        "source": _to_nb_lines(src),
                    }
                )
        nb_dict = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
        out_path.write_text(json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"Wrote notebook: {out_path} ({len(cells)} cells, det_variant={det_variant}, stage={default_stage}, "
        f"rec_width={rec_width}, skip_baseline={skip_baseline}, AST + SyntaxWarning clean)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Kaggle PP-OCRv5 fine-tuning notebook.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "train" / "train_ocr_omniorient.ipynb",
    )
    parser.add_argument("--det-variant", choices=("server", "mobile"), default="server")
    parser.add_argument("--stage", choices=("all", "rec", "det"), default="all")
    parser.add_argument("--rec-width", type=int, default=768)
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    build_notebook(
        args.out,
        default_stage=args.stage,
        rec_width=args.rec_width,
        skip_baseline=args.skip_baseline,
        det_variant=args.det_variant,
    )


if __name__ == "__main__":
    main()
