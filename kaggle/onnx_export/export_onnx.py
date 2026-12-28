import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path("/kaggle/working/output")
WORK_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CANDIDATES = [
    Path("/kaggle/input/ocr-omniorient-onnx-src"),
    Path("/kaggle/input/datasets/popipozxclol/ocr-omniorient-onnx-src"),
]
INPUT_DIR = next((p for p in INPUT_CANDIDATES if p.exists()), None)
if INPUT_DIR is None:
    raise FileNotFoundError(f"Input dir not found in {INPUT_CANDIDATES}")
print("INPUT_DIR:", INPUT_DIR)
print("Host python:", sys.version)
print("Files:", sorted(p.name for p in INPUT_DIR.iterdir()))


def run(cmd):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.check_call(cmd)


# Kaggle Python 3.13 has no paddle2onnx>=2.0 wheels on PyPI; spin up isolated Python 3.11 via uv.
run([sys.executable, "-m", "pip", "install", "-q", "uv"])
VENV_DIR = Path("/tmp/p2o_env")
run(["uv", "venv", str(VENV_DIR), "--python", "3.11"])
VENV_PY = str(VENV_DIR / "bin" / "python")
run(["uv", "pip", "install", "--python", VENV_PY, "setuptools", "paddlepaddle>=3.0.0", "paddle2onnx>=2.0.0", "onnxruntime>=1.18.0", "onnx"])

WORKER_SCRIPT = Path("/tmp/run_export_worker.py")
WORKER_SCRIPT.write_text(
    f'''import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
import paddle2onnx

INPUT_DIR = Path({str(INPUT_DIR)!r})
WORK_DIR = Path({str(WORK_DIR)!r})
STAGE_DIR = Path("/tmp/onnx_stage")
STAGE_DIR.mkdir(parents=True, exist_ok=True)

print("Worker python:", sys.version)
print("paddle2onnx:", getattr(paddle2onnx, "__version__", "unknown"))
print("onnxruntime:", ort.__version__)

MODELS = [
    ("v3_det", "v3_det_inference", [1, 3, 736, 1280]),
    ("v0_rec", "v0_rec_inference", [1, 3, 48, 320]),
    ("v3_rec", "v3_rec_inference", [1, 3, 48, 768]),
]

manifest = {{}}
for name, prefix, dummy_shape in MODELS:
    mdir = STAGE_DIR / name
    mdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(INPUT_DIR / f"{{prefix}}.json", mdir / "inference.json")
    shutil.copy2(INPUT_DIR / f"{{prefix}}.pdiparams", mdir / "inference.pdiparams")
    shutil.copy2(INPUT_DIR / f"{{prefix}}.yml", mdir / "inference.yml")
    shutil.copy2(INPUT_DIR / f"{{prefix}}.yml", WORK_DIR / f"{{name}}.yml")

    onnx_path = WORK_DIR / f"{{name}}.onnx"
    p2o_bin = str(Path(sys.executable).parent / "paddle2onnx")
    cmd = [
        p2o_bin,
        "--model_dir", str(mdir),
        "--model_filename", "inference.json",
        "--params_filename", "inference.pdiparams",
        "--save_file", str(onnx_path),
        "--opset_version", "14",
        "--enable_onnx_checker", "True",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(f"=== {{name}} opset14 exit={{res.returncode}} ===")
    if res.stdout:
        print(res.stdout[-2000:])
    if res.stderr:
        print(res.stderr[-2000:])
    if res.returncode != 0 or not onnx_path.exists():
        cmd_16 = [c if c != "14" else "16" for c in cmd]
        res2 = subprocess.run(cmd_16, capture_output=True, text=True)
        print(f"=== {{name}} opset16 exit={{res2.returncode}} ===")
        if res2.stdout:
            print(res2.stdout[-2000:])
        if res2.stderr:
            print(res2.stderr[-2000:])
        if res2.returncode != 0 or not onnx_path.exists():
            raise RuntimeError(f"paddle2onnx failed for {{name}}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    outs = sess.get_outputs()
    x = np.zeros(dummy_shape, dtype=np.float32)
    y = sess.run(None, {{inp.name: x}})
    manifest[name] = {{
        "onnx": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "input_name": inp.name,
        "input_shape": [s if isinstance(s, int) else str(s) for s in inp.shape],
        "output_names": [o.name for o in outs],
        "output_shapes": [list(arr.shape) for arr in y],
    }}
    print(f"VERIFIED {{name}}: {{manifest[name]}}")

(WORK_DIR / "onnx_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("ALL EXPORTED:", list(manifest.keys()))
''',
    encoding="utf-8",
)
run([VENV_PY, str(WORKER_SCRIPT)])
