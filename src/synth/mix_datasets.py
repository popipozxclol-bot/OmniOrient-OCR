"""Mix existing generated PaddleOCR det/rec datasets via Windows hardlinks without touching sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple


ASSET_DICT_PATH = Path(__file__).resolve().parents[2] / "assets" / "ppocrv5_eslav_dict.txt"
_CROP_SUFFIX_RE = re.compile(r"_L\d+(?:_UD)?$")


def _is_non_upside_down_sample(manifest: Optional[dict]) -> bool:
    """Return True when all crops in a sample are guaranteed non-upside-down (safe for 180-deg dup)."""
    if manifest is None:
        return True
    if "num_upside_down_crops" in manifest:
        return int(manifest["num_upside_down_crops"]) == 0
    bucket = manifest.get("orientation_bucket", "")
    if bucket == "upright_0":
        return True
    if bucket == "upside_down_180":
        return False
    if bucket == "sideways_90_270":
        return abs(float(manifest.get("angle_deg", 90.0)) - 270.0) < 5.0
    if bucket == "arbitrary_angle":
        return abs(float(manifest.get("angle_deg", 180.0))) < 85.0
    return False


def _write_rotated_180_crop(src_crop: Path, dst_crop: Path) -> bool:
    """Create a 180-degree rotated crop file using Unicode-safe byte I/O."""
    import cv2
    import numpy as np

    raw = np.fromfile(str(src_crop), dtype=np.uint8)
    if raw.size == 0:
        return False
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return False
    rot = cv2.rotate(img, cv2.ROTATE_180)
    ext = (dst_crop.suffix or ".png").lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, rot, params)
    if not ok:
        return False
    dst_crop.parent.mkdir(parents=True, exist_ok=True)
    dst_crop.write_bytes(buf.tobytes())
    return True


@dataclass(frozen=True)
class SourceSample:
    """Single full-image record and its associated det/rec annotations inside one source dir."""

    source_dir: Path
    source_idx: int
    split: str
    image_rel_path: str
    det_json: str
    rec_items: Tuple[Tuple[str, str], ...]
    manifest: Optional[dict]


def parse_input_spec(spec: str) -> Tuple[Path, float]:
    """Parse `dir:weight` safely on Windows (handling `C:\\path:weight`) or bare `dir`."""
    if ":" in spec:
        prefix, suffix = spec.rsplit(":", 1)
        try:
            weight = float(suffix)
            if prefix:
                return Path(prefix), weight
        except ValueError:
            pass
    return Path(spec), 1.0


def _link_or_copy(src: Path, dst: Path) -> str:
    """Hardlink `src` to `dst`, falling back to `shutil.copy2` across volumes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _load_split_samples(
    source_dir: Path,
    source_idx: int,
    split_name: str,
    max_rec_len: int,
) -> List[SourceSample]:
    """Load `det`, `rec`, and `eval_manifest.jsonl` items for one split from `source_dir`."""
    det_map: Dict[str, str] = {}
    det_order: List[str] = []
    det_path = source_dir / f"det_{split_name}.txt"
    if det_path.exists():
        for raw_line in det_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip() or "\t" not in raw_line:
                continue
            rel, ann_json = raw_line.split("\t", 1)
            det_map[rel] = ann_json
            det_order.append(rel)

    rec_by_stem: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    rec_path = source_dir / f"rec_{split_name}.txt"
    if rec_path.exists():
        for raw_line in rec_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip() or "\t" not in raw_line:
                continue
            crop_rel, label = raw_line.split("\t", 1)
            if not (1 <= len(label) <= max_rec_len):
                continue
            if not (source_dir / crop_rel).exists():
                continue
            parent_stem = _CROP_SUFFIX_RE.sub("", Path(crop_rel).stem)
            rec_by_stem[parent_stem].append((crop_rel, label))

    manifest_map: Dict[str, dict] = {}
    manifest_order: List[str] = []
    manifest_path = source_dir / "eval_manifest.jsonl"
    if manifest_path.exists():
        for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if row.get("split") != split_name:
                continue
            rel = row.get("image_rel_path", "")
            if rel:
                manifest_map[rel] = row
                manifest_order.append(rel)

    ordered_rels = manifest_order if manifest_order else det_order
    if not ordered_rels:
        return []

    seen: set[str] = set()
    samples: List[SourceSample] = []
    for rel in ordered_rels:
        if rel in seen:
            continue
        seen.add(rel)
        if not (source_dir / rel).exists():
            continue
        stem = Path(rel).stem
        samples.append(
            SourceSample(
                source_dir=source_dir,
                source_idx=source_idx,
                split=split_name,
                image_rel_path=rel,
                det_json=det_map.get(rel, ""),
                rec_items=tuple(rec_by_stem.get(stem, ())),
                manifest=manifest_map.get(rel),
            )
        )
    return samples


def _allocate_quotas(count: int, weights: Sequence[float]) -> List[int]:
    """Allocate `count` integer slots across weights via deterministic largest remainder."""
    if count <= 0:
        return [0] * len(weights)
    total_w = sum(weights)
    if total_w <= 0.0:
        raise ValueError("Total sampling weight for non-empty sources must be > 0.")

    exact = [count * (w / total_w) for w in weights]
    quotas = [int(x) for x in exact]
    remainder = count - sum(quotas)
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - quotas[i], weights[i]), reverse=True)
    for idx in order[:remainder]:
        quotas[idx] += 1
    return quotas


def _sample_from_pool(pool: Sequence[SourceSample], quota: int, rng: random.Random) -> List[SourceSample]:
    """Sample `quota` items from `pool` without unnecessary duplicates until pool exhausted."""
    if quota <= 0 or not pool:
        return []
    chosen: List[SourceSample] = []
    while len(chosen) < quota:
        shuffled = list(pool)
        rng.shuffle(shuffled)
        needed = quota - len(chosen)
        chosen.extend(shuffled[:needed])
    return chosen


def mix_datasets(
    inputs: Sequence[Tuple[Path, float]],
    out_dir: Path,
    train_count: int,
    val_count: int,
    max_rec_len: int = 64,
    seed: int = 42,
    upside_down_dup_prob: float = 0.0,
) -> Dict[str, int]:
    """Mix weighted source datasets into `out_dir` using hardlinks (with copy fallback)."""
    if not (0.0 <= upside_down_dup_prob <= 1.0):
        raise ValueError(f"upside_down_dup_prob must be in [0.0, 1.0], got {upside_down_dup_prob}")
    if not inputs:
        raise ValueError("At least one input dataset is required.")
    out_resolved = out_dir.resolve()
    for src_dir, weight in inputs:
        if weight < 0.0:
            raise ValueError(f"Negative weight {weight} for {src_dir}")
        if not src_dir.exists():
            raise FileNotFoundError(f"Input dataset directory does not exist: {src_dir}")
        if src_dir.resolve() == out_resolved:
            raise ValueError(f"Output directory cannot match an input directory: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    dup_rng = random.Random(seed + 7919)

    all_manifest_rows: List[dict] = []
    stats: Dict[str, int] = {
        "train_images": 0,
        "val_images": 0,
        "train_det_lines": 0,
        "val_det_lines": 0,
        "train_rec_crops": 0,
        "val_rec_crops": 0,
        "upside_down_dups": 0,
        "hardlinks": 0,
        "copies": 0,
    }

    for split_name, target_count in (("train", train_count), ("val", val_count)):
        pools: List[List[SourceSample]] = []
        active_weights: List[float] = []
        for src_idx, (src_dir, weight) in enumerate(inputs):
            pool = _load_split_samples(src_dir, src_idx, split_name, max_rec_len=max_rec_len)
            if pool and weight > 0.0:
                pools.append(pool)
                active_weights.append(weight)

        if target_count > 0 and not pools:
            raise RuntimeError(f"No valid samples found for split '{split_name}' across inputs.")

        quotas = _allocate_quotas(target_count, active_weights) if pools else []
        selected: List[SourceSample] = []
        for pool, quota in zip(pools, quotas):
            selected.extend(_sample_from_pool(pool, quota, rng))
        rng.shuffle(selected)

        det_lines: List[str] = []
        rec_lines: List[str] = []
        src_counter: Counter[str] = Counter()

        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "rec_images" / split_name).mkdir(parents=True, exist_ok=True)

        for out_idx, sample in enumerate(selected):
            src_img = sample.source_dir / sample.image_rel_path
            img_ext = src_img.suffix or ".png"
            out_stem = f"{split_name}_{out_idx:05d}"
            out_img_rel = f"images/{split_name}/{out_stem}{img_ext}"
            mode = _link_or_copy(src_img, out_dir / out_img_rel)
            stats["hardlinks" if mode == "hardlink" else "copies"] += 1

            if sample.det_json:
                det_lines.append(f"{out_img_rel}\t{sample.det_json}")

            kept_crops = 0
            can_dup_ud = (
                split_name == "train"
                and upside_down_dup_prob > 0.0
                and _is_non_upside_down_sample(sample.manifest)
            )
            for crop_idx, (crop_rel, label) in enumerate(sample.rec_items):
                src_crop = sample.source_dir / crop_rel
                crop_ext = src_crop.suffix or img_ext
                out_crop_rel = f"rec_images/{split_name}/{out_stem}_L{crop_idx:03d}{crop_ext}"
                c_mode = _link_or_copy(src_crop, out_dir / out_crop_rel)
                stats["hardlinks" if c_mode == "hardlink" else "copies"] += 1
                rec_lines.append(f"{out_crop_rel}\t{label}")
                kept_crops += 1
                if can_dup_ud and dup_rng.random() < upside_down_dup_prob:
                    ud_crop_rel = f"rec_images/{split_name}/{out_stem}_L{crop_idx:03d}_UD{crop_ext}"
                    if _write_rotated_180_crop(src_crop, out_dir / ud_crop_rel):
                        rec_lines.append(f"{ud_crop_rel}\t{label}")
                        stats["upside_down_dups"] += 1

            manifest_row = dict(sample.manifest) if sample.manifest is not None else {
                "split": split_name,
                "source_type": "unknown",
                "orientation_bucket": "unknown",
            }
            manifest_row["id"] = out_stem
            manifest_row["split"] = split_name
            manifest_row["image_rel_path"] = out_img_rel
            manifest_row["num_rec_crops"] = kept_crops
            manifest_row["mixed_from"] = str(sample.source_dir)
            all_manifest_rows.append(manifest_row)
            src_counter[str(sample.source_dir)] += 1

        if split_name == "val" and len(rec_lines) > 1:
            random.Random(seed + 1009).shuffle(rec_lines)

        (out_dir / f"det_{split_name}.txt").write_text(
            "\n".join(det_lines) + ("\n" if det_lines else ""),
            encoding="utf-8",
        )
        (out_dir / f"rec_{split_name}.txt").write_text(
            "\n".join(rec_lines) + ("\n" if rec_lines else ""),
            encoding="utf-8",
        )
        stats[f"{split_name}_images"] = len(selected)
        stats[f"{split_name}_det_lines"] = len(det_lines)
        stats[f"{split_name}_rec_crops"] = len(rec_lines)
        print(
            f"[mix:{split_name}] images={len(selected)} | det={len(det_lines)} | "
            f"rec={len(rec_lines)} | from={dict(src_counter)}",
            flush=True,
        )

    dict_src = next((d / "eslav_dict.txt" for d, _ in inputs if (d / "eslav_dict.txt").exists()), None)
    if dict_src is None and ASSET_DICT_PATH.exists():
        dict_src = ASSET_DICT_PATH
    if dict_src is not None:
        shutil.copy2(dict_src, out_dir / "eslav_dict.txt")

    with (out_dir / "eval_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in all_manifest_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Mixed dataset written to {out_dir.resolve()} "
        f"(hardlinks={stats['hardlinks']}, copies={stats['copies']})",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix multiple generated PaddleOCR datasets via hardlinks.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input dataset specs as dir:weight (e.g. data/v1:0.35 data/v2:0.65).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=40)
    parser.add_argument("--max-rec-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upside-down-dup-prob",
        type=float,
        default=0.0,
        help="Probability of adding a 180-deg rotated duplicate (*_UD) for non-upside-down rec_train crops.",
    )
    args = parser.parse_args()

    parsed_inputs = [parse_input_spec(spec) for spec in args.inputs]
    mix_datasets(
        inputs=parsed_inputs,
        out_dir=args.out_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        max_rec_len=args.max_rec_len,
        seed=args.seed,
        upside_down_dup_prob=args.upside_down_dup_prob,
    )


if __name__ == "__main__":
    main()
