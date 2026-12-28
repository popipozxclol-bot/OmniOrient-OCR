"""CLI dataset generator producing PaddleOCR det/rec annotations, ShareGPT JSON, and manifests."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import tarfile
import time
from typing import Dict, List, Optional, Tuple

from src.synth.corpus import load_corpus_bank
from src.synth.degradations import PROFILES
from src.synth.fonts import FontCatalog, discover_fonts
from src.synth.renderers import (
    ORIENTATION_BUCKETS,
    SOURCE_TYPES,
    SOURCE_WEIGHTS,
    SOURCE_WEIGHTS_BY_PROFILE,
    extract_line_crop,
    ordered_det_points,
    render_sample,
)


ASSET_DICT_PATH = Path(__file__).resolve().parents[2] / "assets" / "ppocrv5_eslav_dict.txt"

BUCKET_WEIGHTS = {
    "upright_0": 0.15,
    "upside_down_180": 0.20,
    "sideways_90_270": 0.10,
    "arbitrary_angle": 0.35,
    "mixed_orientation": 0.20,
}

BUCKET_WEIGHTS_BY_PROFILE: Dict[str, Dict[str, float]] = {
    "balanced": BUCKET_WEIGHTS,
    "v2_ui_clean": {
        "upright_0": 0.16,
        "upside_down_180": 0.28,
        "sideways_90_270": 0.14,
        "arbitrary_angle": 0.24,
        "mixed_orientation": 0.18,
    },
    "uniform": {b: 1.0 / len(ORIENTATION_BUCKETS) for b in ORIENTATION_BUCKETS},
}

# Process-local worker caches initialized once per spawned worker process.
_WORKER_CATALOG: Optional[FontCatalog] = None
_WORKER_DICT_CHARS: Optional[set[str]] = None


def _weighted_choice(rng: random.Random, weights: Dict[str, float]) -> str:
    return rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


def _load_allowed_dict_chars() -> Optional[set[str]]:
    if not ASSET_DICT_PATH.exists():
        return None
    chars = set(ASSET_DICT_PATH.read_text(encoding="utf-8").splitlines())
    chars.add(" ")
    return chars


def _init_worker() -> None:
    global _WORKER_CATALOG, _WORKER_DICT_CHARS
    _WORKER_CATALOG = discover_fonts()
    _WORKER_DICT_CHARS = _load_allowed_dict_chars()
    load_corpus_bank()


def _sanitize_rec_label(text: str, allowed_chars: Optional[set[str]]) -> str:
    clean = " ".join(text.replace("\t", " ").splitlines()).strip()
    if not clean:
        return ""
    if allowed_chars is not None:
        filtered = "".join(ch for ch in clean if ch in allowed_chars).strip()
        return filtered
    return clean


def _render_and_save_one(task: Tuple) -> dict:
    (
        split_name,
        idx,
        sample_seed,
        bucket,
        source_type,
        forced_intensity,
        output_dir_str,
        dataset_prefix,
        max_rec_len,
        save_rec_crops,
        profile,
        archive_mode,
    ) = task

    global _WORKER_CATALOG, _WORKER_DICT_CHARS
    if _WORKER_CATALOG is None:
        _init_worker()
    assert _WORKER_CATALOG is not None

    output_dir = Path(output_dir_str)
    img_dir = output_dir / "images" / split_name
    rec_dir = output_dir / "rec_images" / split_name

    rng = random.Random(sample_seed)
    sample = render_sample(
        _WORKER_CATALOG,
        rng,
        orientation_bucket=bucket,
        source_type=source_type,
        forced_intensity=forced_intensity,
        profile=profile,
        max_rec_len=max_rec_len,
    )

    save_jpg = "jpeg_recompress" in sample.noise_modifiers or (
        sample.source_type in ("phone_photo_paper", "phone_photo_screen") and rng.random() < 0.45
    )
    ext = "jpg" if save_jpg else "png"
    filename = f"{split_name}_{idx:05d}.{ext}"
    image_bytes: Optional[bytes] = None
    if archive_mode:
        buf = io.BytesIO()
        if save_jpg:
            sample.image.save(buf, format="JPEG", quality=rng.randint(68, 92))
        else:
            sample.image.save(buf, format="PNG")
        image_bytes = buf.getvalue()
    else:
        abs_img_path = img_dir / filename
        if save_jpg:
            sample.image.save(abs_img_path, format="JPEG", quality=rng.randint(68, 92))
        else:
            sample.image.save(abs_img_path, format="PNG")

    rel_from_dataset = f"images/{split_name}/{filename}"
    rel_for_llamafactory = f"{dataset_prefix}/{rel_from_dataset}"

    det_items: List[dict] = []
    rec_lines: List[str] = []
    rec_blobs: List[Tuple[str, bytes]] = []
    n_upside_down = 0

    for line_idx, tracked in enumerate(sample.lines):
        label = _sanitize_rec_label(tracked.text, _WORKER_DICT_CHARS)
        if not label:
            continue
        if tracked.kind in ("det", "both"):
            pts = ordered_det_points(tracked.points)
            det_items.append({"transcription": label, "points": pts})
        if save_rec_crops and tracked.kind in ("rec", "both") and len(label) <= max_rec_len:
            crop_img, is_upside_down = extract_line_crop(sample.image, tracked.points)
            if crop_img.width >= 10 and crop_img.height >= 8:
                crop_name = f"{split_name}_{idx:05d}_L{line_idx:03d}.{ext}"
                rec_rel = f"rec_images/{split_name}/{crop_name}"
                if archive_mode:
                    cbuf = io.BytesIO()
                    if save_jpg:
                        crop_img.save(cbuf, format="JPEG", quality=rng.randint(76, 94))
                    else:
                        crop_img.save(cbuf, format="PNG")
                    rec_blobs.append((rec_rel, cbuf.getvalue()))
                else:
                    crop_path = rec_dir / crop_name
                    if save_jpg:
                        crop_img.save(crop_path, format="JPEG", quality=rng.randint(76, 94))
                    else:
                        crop_img.save(crop_path, format="PNG")
                rec_lines.append(f"{rec_rel}\t{label}")
                if is_upside_down:
                    n_upside_down += 1

    det_line = f"{rel_from_dataset}\t{json.dumps(det_items, ensure_ascii=False)}" if det_items else ""

    return {
        "image_rel": rel_from_dataset,
        "image_bytes": image_bytes,
        "rec_blobs": rec_blobs,
        "sharegpt": {
            "messages": [
                {"role": "user", "content": f"<image>{sample.prompt}"},
                {"role": "assistant", "content": sample.ground_truth},
            ],
            "images": [rel_for_llamafactory],
        },
        "manifest": {
            "id": f"{split_name}_{idx:05d}",
            "split": split_name,
            "profile": profile,
            "task": sample.task,
            "prompt": sample.prompt,
            "orientation_bucket": sample.orientation_bucket,
            "angle_deg": sample.angle_deg,
            "source_type": sample.source_type,
            "noise_intensity": sample.noise_intensity,
            "noise_modifiers": list(sample.noise_modifiers),
            "font_families": list(sample.font_families),
            "width": sample.image.width,
            "height": sample.image.height,
            "image_rel_path": rel_from_dataset,
            "num_lines": len(det_items),
            "num_rec_crops": len(rec_lines),
            "num_upside_down_crops": n_upside_down,
            "ground_truth": sample.ground_truth,
        },
        "det_line": det_line,
        "rec_lines": rec_lines,
        "stats": {
            "bucket": bucket,
            "source_type": sample.source_type,
            "intensity": sample.noise_intensity,
            "rec_crops": len(rec_lines),
            "upside_down_crops": n_upside_down,
        },
    }


def _write_tar_dir(tar_fh: tarfile.TarFile, rel_dir: str, mtime: int) -> None:
    ti = tarfile.TarInfo(name=rel_dir.rstrip("/") + "/")
    ti.type = tarfile.DIRTYPE
    ti.mode = 0o755
    ti.mtime = mtime
    tar_fh.addfile(ti)


def _write_tar_bytes(tar_fh: tarfile.TarFile, rel_path: str, data: bytes, mtime: int) -> None:
    ti = tarfile.TarInfo(name=rel_path)
    ti.size = len(data)
    ti.mode = 0o644
    ti.mtime = mtime
    tar_fh.addfile(ti, io.BytesIO(data))


def _write_rec_pack_records(pack_fh: io.BufferedWriter, rec_blobs: List[Tuple[str, bytes]]) -> int:
    written = 0
    for rec_rel, blob in rec_blobs:
        if not blob:
            raise ValueError(f"Empty encoded crop blob for {rec_rel}")
        rel_bytes = rec_rel.encode("utf-8")
        pack_fh.write(struct.pack("<H", len(rel_bytes)))
        pack_fh.write(rel_bytes)
        pack_fh.write(struct.pack("<I", len(blob)))
        pack_fh.write(blob)
        written += 1
    return written


def generate_split(
    split_name: str,
    count: int,
    output_dir: Path,
    dataset_prefix: str,
    rng: random.Random,
    forced_intensity: str | None = None,
    stratify_sources: bool = False,
    workers: int = 1,
    max_rec_len: int = 64,
    save_rec_crops: bool = True,
    profile: str = "balanced",
    tar_writer: Optional[tarfile.TarFile] = None,
    rec_pack_fh: Optional[io.BufferedWriter] = None,
    archive_chunk_size: int = 64,
) -> tuple[List[dict], List[dict], List[str], List[str]]:
    """Generate full images, PaddleOCR det/rec annotations, ShareGPT records, and manifests."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    catalog = discover_fonts()
    if not catalog.all_fonts:
        raise RuntimeError("No Cyrillic-capable TTF fonts found.")

    archive_mode = tar_writer is not None
    archive_mtime = int(time.time())
    if archive_mode:
        _write_tar_dir(tar_writer, f"images/{split_name}", archive_mtime)
    else:
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        if save_rec_crops:
            (output_dir / "rec_images" / split_name).mkdir(parents=True, exist_ok=True)

    bucket_weights = BUCKET_WEIGHTS_BY_PROFILE[profile]
    source_weights = SOURCE_WEIGHTS_BY_PROFILE[profile]
    tasks: List[Tuple] = []
    for idx in range(count):
        if split_name == "val":
            bucket = ORIENTATION_BUCKETS[idx % len(ORIENTATION_BUCKETS)]
        elif profile == "uniform" and stratify_sources:
            bucket = ORIENTATION_BUCKETS[(idx // len(SOURCE_TYPES)) % len(ORIENTATION_BUCKETS)]
        else:
            bucket = _weighted_choice(rng, bucket_weights)
        source_type = (
            SOURCE_TYPES[idx % len(SOURCE_TYPES)]
            if (stratify_sources or profile == "uniform")
            else _weighted_choice(rng, source_weights)
        )
        sample_seed = rng.getrandbits(64)
        tasks.append(
            (
                split_name,
                idx,
                sample_seed,
                bucket,
                source_type,
                forced_intensity,
                str(output_dir),
                dataset_prefix,
                max_rec_len,
                save_rec_crops,
                profile,
                archive_mode,
            )
        )
    rec_val_shuffle_seed = rng.getrandbits(64)

    t_start = time.perf_counter()
    report_every = 250 if count >= 500 else max(50, count)

    sharegpt_records: List[dict] = []
    manifest_rows: List[dict] = []
    det_lines: List[str] = []
    rec_lines: List[str] = []
    bucket_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    intensity_counts: Counter[str] = Counter()
    total_crops = 0
    total_upside_down = 0

    def _consume(done_idx: int, res: dict) -> None:
        nonlocal total_crops, total_upside_down
        if tar_writer is not None and res["image_bytes"] is not None:
            _write_tar_bytes(tar_writer, res["image_rel"], res["image_bytes"], archive_mtime)
        if rec_pack_fh is not None and res["rec_blobs"]:
            _write_rec_pack_records(rec_pack_fh, res["rec_blobs"])
        res["image_bytes"] = None
        res["rec_blobs"] = ()
        sharegpt_records.append(res["sharegpt"])
        manifest_rows.append(res["manifest"])
        if res["det_line"]:
            det_lines.append(res["det_line"])
        rec_lines.extend(res["rec_lines"])
        st = res["stats"]
        bucket_counts[st["bucket"]] += 1
        source_counts[st["source_type"]] += 1
        intensity_counts[st["intensity"]] += 1
        total_crops += st["rec_crops"]
        total_upside_down += st["upside_down_crops"]
        if count >= 200 and (done_idx % report_every == 0 or done_idx == count):
            elapsed = max(0.01, time.perf_counter() - t_start)
            rate = done_idx / elapsed
            eta_min = (count - done_idx) / max(0.01, rate) / 60.0
            print(
                f"[{split_name}] {done_idx}/{count} ({100.0 * done_idx / count:.1f}%) | "
                f"{rate:.2f} img/s | crops={total_crops} | ETA {eta_min:.1f} min",
                flush=True,
            )

    step = max(1, int(archive_chunk_size)) if archive_mode else max(1, count)
    if workers > 1 and count > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            done_idx = 0
            for start in range(0, len(tasks), step):
                chunk = tasks[start : start + step]
                map_chunk = max(1, min(4, len(chunk) // max(1, workers * 2) or 1))
                for res in ex.map(_render_and_save_one, chunk, chunksize=map_chunk):
                    done_idx += 1
                    _consume(done_idx, res)
    else:
        _init_worker()
        for done_idx, t in enumerate(tasks, start=1):
            _consume(done_idx, _render_and_save_one(t))

    if split_name == "val" and len(rec_lines) > 1:
        random.Random(rec_val_shuffle_seed).shuffle(rec_lines)

    print(
        f"[{split_name}] images={count} | rec_crops={total_crops} (upside_down={total_upside_down}) | "
        f"buckets={dict(bucket_counts)} | intensities={dict(intensity_counts)} | sources={dict(source_counts)}",
        flush=True,
    )
    return sharegpt_records, manifest_rows, det_lines, rec_lines


def build_dataset_info(dataset_prefix: str) -> dict:
    base_cols = {"messages": "messages", "images": "images"}
    base_tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    }
    return {
        f"{dataset_prefix}_train": {
            "file_name": f"{dataset_prefix}_train.json",
            "formatting": "sharegpt",
            "columns": base_cols,
            "tags": base_tags,
        },
        f"{dataset_prefix}_val": {
            "file_name": f"{dataset_prefix}_val.json",
            "formatting": "sharegpt",
            "columns": base_cols,
            "tags": base_tags,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PaddleOCR det/rec + ShareGPT multi-orientation dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/synth_v5"))
    parser.add_argument("--dataset-prefix", type=str, default="ocr_omniorient")
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--max-rec-len", type=int, default=64)
    parser.add_argument("--no-rec-crops", action="store_true")
    parser.add_argument(
        "--intensity",
        choices=("auto", "pristine", "light", "medium", "heavy_combo"),
        default="auto",
    )
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--stratify-sources", action="store_true")
    parser.add_argument(
        "--archive-mode",
        action="store_true",
        help="Stream generated scenes directly from bounded RAM chunks into images_and_crops.tar and rec_pack.dat without writing loose image files.",
    )
    parser.add_argument("--archive-chunk-size", type=int, default=64)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    forced = None if args.intensity == "auto" else args.intensity
    save_rec = not args.no_rec_crops

    if args.archive_mode:
        tar_tmp = args.output_dir / ".images_and_crops.tar.tmp"
        tar_final = args.output_dir / "images_and_crops.tar"
        pack_tmp = args.output_dir / ".rec_pack.dat.tmp"
        pack_final = args.output_dir / "rec_pack.dat"
        rec_fh: Optional[io.BufferedWriter] = None
        try:
            with tarfile.open(tar_tmp, mode="w") as tar_fh:
                _write_tar_dir(tar_fh, "images", int(time.time()))
                if save_rec:
                    rec_fh = open(pack_tmp, "wb", buffering=8 * 1024 * 1024)
                    rec_fh.write(b"OMNIPAK1")
                    rec_fh.write(struct.pack("<I", 0))
                train_records, train_manifest, train_det, train_rec = generate_split(
                    split_name="train",
                    count=args.train_count,
                    output_dir=args.output_dir,
                    dataset_prefix=args.dataset_prefix,
                    rng=rng,
                    forced_intensity=forced,
                    stratify_sources=args.stratify_sources,
                    workers=args.workers,
                    max_rec_len=args.max_rec_len,
                    save_rec_crops=save_rec,
                    profile=args.profile,
                    tar_writer=tar_fh,
                    rec_pack_fh=rec_fh,
                    archive_chunk_size=args.archive_chunk_size,
                )
                val_records, val_manifest, val_det, val_rec = generate_split(
                    split_name="val",
                    count=args.val_count,
                    output_dir=args.output_dir,
                    dataset_prefix=args.dataset_prefix,
                    rng=rng,
                    forced_intensity=forced,
                    stratify_sources=True,
                    workers=args.workers,
                    max_rec_len=args.max_rec_len,
                    save_rec_crops=save_rec,
                    profile=args.profile,
                    tar_writer=tar_fh,
                    rec_pack_fh=rec_fh,
                    archive_chunk_size=args.archive_chunk_size,
                )
                if rec_fh is not None:
                    total_pack = len(train_rec) + len(val_rec)
                    rec_fh.flush()
                    rec_fh.seek(8)
                    rec_fh.write(struct.pack("<I", total_pack))
                    rec_fh.close()
                    rec_fh = None
            tar_tmp.replace(tar_final)
            if save_rec and pack_tmp.exists():
                pack_tmp.replace(pack_final)
                print(
                    f"Streamed OMNIPAK1 archive -> {pack_final} ({len(train_rec) + len(val_rec)} crops, "
                    f"{pack_final.stat().st_size / 1e6:.2f} MB)",
                    flush=True,
                )
            print(f"Streamed images tar -> {tar_final} ({tar_final.stat().st_size / 1e6:.2f} MB)", flush=True)
        except Exception:
            if rec_fh is not None and not rec_fh.closed:
                rec_fh.close()
            tar_tmp.unlink(missing_ok=True)
            pack_tmp.unlink(missing_ok=True)
            raise
    else:
        train_records, train_manifest, train_det, train_rec = generate_split(
            split_name="train",
            count=args.train_count,
            output_dir=args.output_dir,
            dataset_prefix=args.dataset_prefix,
            rng=rng,
            forced_intensity=forced,
            stratify_sources=args.stratify_sources,
            workers=args.workers,
            max_rec_len=args.max_rec_len,
            save_rec_crops=save_rec,
            profile=args.profile,
        )
        val_records, val_manifest, val_det, val_rec = generate_split(
            split_name="val",
            count=args.val_count,
            output_dir=args.output_dir,
            dataset_prefix=args.dataset_prefix,
            rng=rng,
            forced_intensity=forced,
            stratify_sources=True,
            workers=args.workers,
            max_rec_len=args.max_rec_len,
            save_rec_crops=save_rec,
            profile=args.profile,
        )

    (args.output_dir / "det_train.txt").write_text("\n".join(train_det) + ("\n" if train_det else ""), encoding="utf-8")
    (args.output_dir / "det_val.txt").write_text("\n".join(val_det) + ("\n" if val_det else ""), encoding="utf-8")
    if save_rec:
        (args.output_dir / "rec_train.txt").write_text("\n".join(train_rec) + ("\n" if train_rec else ""), encoding="utf-8")
        (args.output_dir / "rec_val.txt").write_text("\n".join(val_rec) + ("\n" if val_rec else ""), encoding="utf-8")
    if ASSET_DICT_PATH.exists():
        shutil.copy2(ASSET_DICT_PATH, args.output_dir / "eslav_dict.txt")

    (args.output_dir / f"{args.dataset_prefix}_train.json").write_text(
        json.dumps(train_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / f"{args.dataset_prefix}_val.json").write_text(
        json.dumps(val_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "dataset_info.json").write_text(
        json.dumps(build_dataset_info(args.dataset_prefix), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (args.output_dir / "eval_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in [*train_manifest, *val_manifest]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Dataset written cleanly to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
