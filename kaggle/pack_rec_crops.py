"""Pack PaddleOCR recognition crops into a sequential OMNIPAK1 binary archive.

Eliminates Kaggle FUSE per-file open() stalls by bundling all crops under
``rec_images/`` (validated against ``rec_*.txt``) into ``rec_pack.dat`` using
the exact OMNIPAK1 binary schema unpacked by the training notebook:

    Header:  8 bytes magic (b"OMNIPAK1") + uint32le record_count
    Records: [uint16le path_len][utf-8 posix_rel_path][uint32le blob_len][raw bytes]
"""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import struct
from typing import Dict, List, Optional, Sequence, Tuple


PACK_MAGIC = b"OMNIPAK1"
MAX_UINT16 = 0xFFFF
MAX_UINT32 = 0xFFFFFFFF


def _normalize_rel_path(rel_str: str) -> str:
    rel_clean = rel_str.replace("\\", "/").strip()
    if not rel_clean:
        raise ValueError("Empty relative crop path")
    pure = PurePosixPath(rel_clean)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe relative crop path: {rel_str!r}")
    return pure.as_posix()


def collect_rec_crop_paths(
    dataset_dir: Path,
    include_unreferenced: bool = False,
) -> List[str]:
    """Collect and validate deterministic POSIX relative crop paths under dataset_dir."""
    dataset_dir = dataset_dir.resolve()
    txt_files = sorted(dataset_dir.glob("rec_*.txt"))
    referenced: set[str] = set()

    for txt_path in txt_files:
        for line_no, raw_ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_ln.strip():
                continue
            if "\t" not in raw_ln:
                raise ValueError(f"Missing tab separator at {txt_path}:{line_no}: {raw_ln!r}")
            rel_raw, _label = raw_ln.split("\t", 1)
            rel = _normalize_rel_path(rel_raw)
            crop_file = dataset_dir / rel
            if not crop_file.is_file():
                raise FileNotFoundError(f"Crop referenced in {txt_path}:{line_no} does not exist: {crop_file}")
            referenced.add(rel)

    rec_images_dir = dataset_dir / "rec_images"
    disk_crops: set[str] = set()
    if rec_images_dir.is_dir():
        for fp in rec_images_dir.rglob("*"):
            if fp.is_file():
                disk_crops.add(fp.relative_to(dataset_dir).as_posix())

    if referenced:
        selected = referenced | disk_crops if include_unreferenced else referenced
    else:
        selected = disk_crops

    if not selected:
        raise FileNotFoundError(
            f"No recognition crops found via rec_*.txt or rec_images/ under {dataset_dir}"
        )
    return sorted(selected)


def verify_rec_pack(pack_path: Path, expected_count: Optional[int] = None) -> Dict[str, object]:
    """Verify OMNIPAK1 archive integrity (magic, record count, lengths, UTF-8 paths, exact EOF)."""
    if not pack_path.is_file():
        raise FileNotFoundError(f"Pack file not found: {pack_path}")

    file_size = pack_path.stat().st_size
    if file_size < 12:
        raise ValueError(f"Corrupt pack (too small: {file_size} bytes): {pack_path}")

    first_rel: Optional[str] = None
    last_rel: Optional[str] = None
    with open(pack_path, "rb", buffering=16 * 1024 * 1024) as rf:
        magic = rf.read(8)
        if magic != PACK_MAGIC:
            raise ValueError(f"Bad pack magic {magic!r}, expected {PACK_MAGIC!r}")
        count = struct.unpack("<I", rf.read(4))[0]
        if expected_count is not None and count != expected_count:
            raise ValueError(f"Pack count mismatch: got {count}, expected {expected_count}")

        for idx in range(count):
            hdr_nlen = rf.read(2)
            if len(hdr_nlen) != 2:
                raise ValueError(f"Truncated path length header at record {idx}")
            nlen = struct.unpack("<H", hdr_nlen)[0]
            rel_bytes = rf.read(nlen)
            if len(rel_bytes) != nlen:
                raise ValueError(f"Truncated path bytes at record {idx}")
            rel = rel_bytes.decode("utf-8")
            hdr_dlen = rf.read(4)
            if len(hdr_dlen) != 4:
                raise ValueError(f"Truncated data length header at record {idx} ({rel})")
            dlen = struct.unpack("<I", hdr_dlen)[0]
            blob = rf.read(dlen)
            if len(blob) != dlen:
                raise ValueError(f"Truncated image payload at record {idx} ({rel})")
            if idx == 0:
                first_rel = rel
            last_rel = rel

        trailing = rf.read(1)
        if trailing:
            raise ValueError(f"Unexpected trailing bytes after {count} records in {pack_path}")

    return {
        "pack_path": str(pack_path),
        "count": count,
        "total_bytes": file_size,
        "first_rel": first_rel,
        "last_rel": last_rel,
    }


def pack_rec_crops(
    dataset_dir: Path,
    out_dir: Path,
    max_bytes: Optional[int] = None,
    include_unreferenced: bool = False,
    verify: bool = False,
) -> Dict[str, object]:
    """Pack recognition crop files from dataset_dir into out_dir/rec_pack.dat."""
    dataset_dir = dataset_dir.resolve()
    out_dir = out_dir.resolve()
    rel_paths = collect_rec_crop_paths(dataset_dir, include_unreferenced=include_unreferenced)

    if len(rel_paths) > MAX_UINT32:
        raise ValueError(f"Too many crops ({len(rel_paths)}) for uint32 header")

    entries: List[Tuple[bytes, Path, int]] = []
    projected_bytes = 12  # 8-byte magic + 4-byte uint32 count
    for rel in rel_paths:
        rel_bytes = rel.encode("utf-8")
        if len(rel_bytes) > MAX_UINT16:
            raise ValueError(f"Relative path exceeds 65535 bytes: {rel}")
        src_file = dataset_dir / rel
        dlen = src_file.stat().st_size
        if dlen == 0:
            raise ValueError(f"Empty crop image file: {src_file}")
        if dlen > MAX_UINT32:
            raise ValueError(f"Crop file exceeds 4 GiB limit: {src_file} ({dlen} bytes)")
        entries.append((rel_bytes, src_file, dlen))
        projected_bytes += 2 + len(rel_bytes) + 4 + dlen

    if max_bytes is not None and projected_bytes > max_bytes:
        raise ValueError(
            f"Projected rec_pack.dat size ({projected_bytes:,} bytes / {projected_bytes / 1e6:.2f} MB) "
            f"exceeds --max-bytes ({max_bytes:,} bytes / {max_bytes / 1e6:.2f} MB)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = out_dir / "rec_pack.dat"
    tmp_path = out_dir / ".rec_pack.dat.tmp"

    try:
        with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as wf:
            wf.write(PACK_MAGIC)
            wf.write(struct.pack("<I", len(entries)))
            for rel_bytes, src_file, dlen in entries:
                blob = src_file.read_bytes()
                if len(blob) != dlen:
                    raise IOError(f"File size changed while packing {src_file}: {len(blob)} != {dlen}")
                wf.write(struct.pack("<H", len(rel_bytes)))
                wf.write(rel_bytes)
                wf.write(struct.pack("<I", dlen))
                wf.write(blob)
        tmp_path.replace(pack_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    actual_bytes = pack_path.stat().st_size
    if actual_bytes != projected_bytes:
        raise IOError(f"Packed size mismatch: wrote {actual_bytes}, expected {projected_bytes}")

    result: Dict[str, object] = {
        "pack_path": str(pack_path),
        "count": len(entries),
        "total_bytes": actual_bytes,
    }
    if verify:
        verify_info = verify_rec_pack(pack_path, expected_count=len(entries))
        result["verified"] = True
        result["first_rel"] = verify_info["first_rel"]
        result["last_rel"] = verify_info["last_rel"]
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack PaddleOCR rec_images/ + rec_*.txt into sequential OMNIPAK1 rec_pack.dat."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset directory containing rec_images/ and rec_*.txt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for rec_pack.dat (defaults to --dataset-dir)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Fail cleanly if projected rec_pack.dat exceeds this byte limit",
    )
    parser.add_argument(
        "--include-unreferenced",
        action="store_true",
        help="Also pack image files under rec_images/ not listed in rec_*.txt",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read back and verify OMNIPAK1 header, count, and record boundaries after writing",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir if args.out_dir is not None else args.dataset_dir
    res = pack_rec_crops(
        dataset_dir=args.dataset_dir,
        out_dir=out_dir,
        max_bytes=args.max_bytes,
        include_unreferenced=args.include_unreferenced,
        verify=args.verify,
    )
    print(
        f"Packed {res['count']} crops -> {res['pack_path']} "
        f"({res['total_bytes']:,} bytes / {res['total_bytes'] / 1e6:.2f} MB)"
        + (" [verified]" if res.get("verified") else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
