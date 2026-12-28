"""Unit tests for local inference helpers: Unicode paths, UI upscaling, box rescaling, bucketing, and visualization."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.eval.infer_local import (
    DEFAULT_DET_DB_BOX_THRESH,
    DEFAULT_DET_DB_THRESH,
    DEFAULT_DET_DB_UNCLIP_RATIO,
    DEFAULT_DET_LIMIT_SIDE_LEN,
    UI_DET_DB_BOX_THRESH,
    UI_DET_DB_THRESH,
    UI_DET_DB_UNCLIP_RATIO,
    UI_DET_LIMIT_SIDE_LEN,
    build_aspect_ratio_batches,
    build_text_system,
    draw_predictions,
    expand_quad_vertically,
    find_onnx_model,
    imread_unicode,
    imwrite_unicode,
    maybe_upscale_image,
    recognize_crops_bucketed,
    rescale_boxes,
    resolve_backend,
    resolve_cpu_threads,
    resolve_det_geometry_params,
    resolve_inference_params,
    resolve_rec_image_shape,
    run_ocr,
    to_ascii_short_path,
)


class _FakeDetector:
    def __init__(self, boxes_on_work_im):
        self.boxes = boxes_on_work_im
        self.seen_shapes = []

    def __call__(self, im):
        self.seen_shapes.append(im.shape[:2])
        return np.array(self.boxes, dtype=np.float32), 0.12


class _FakeRecognizer:
    def __init__(self):
        self.batch_shapes = []

    def __call__(self, img_list):
        self.batch_shapes.append([im.shape[:2] for im in img_list])
        out = []
        for im in img_list:
            h, w = im.shape[:2]
            out.append((f"crop_{w}x{h}", 0.91 if w < 300 else 0.40))
        return out, 0.05


class TestInferLocal(unittest.TestCase):
    def test_unicode_path_roundtrip_and_short_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "тестовая папка Ёж" / "скрин_01.png"
            img = np.zeros((24, 36, 3), dtype=np.uint8)
            img[:, :, 1] = 180
            img[4:12, 6:20, 2] = 240

            imwrite_unicode(nested, img)
            self.assertTrue(nested.exists())

            loaded = imread_unicode(nested)
            self.assertEqual(loaded.shape, img.shape)
            self.assertTrue(np.array_equal(loaded, img))

            short = to_ascii_short_path(nested)
            self.assertTrue(Path(short).exists())

            with self.assertRaises(FileNotFoundError):
                imread_unicode(Path(tmp) / "нет_файла.png")

    def test_maybe_upscale_and_rescale_boxes(self) -> None:
        small = np.zeros((180, 320, 3), dtype=np.uint8)
        same, sx, sy = maybe_upscale_image(small, enabled=False)
        self.assertIs(same, small)
        self.assertEqual((sx, sy), (1.0, 1.0))

        up, sx, sy = maybe_upscale_image(small, enabled=True)
        self.assertEqual(up.shape, (360, 640, 3))
        self.assertEqual((sx, sy), (2.0, 2.0))

        large = np.zeros((900, 1600, 3), dtype=np.uint8)
        not_up, sx2, sy2 = maybe_upscale_image(large, enabled=True)
        self.assertIs(not_up, large)
        self.assertEqual((sx2, sy2), (1.0, 1.0))

        boxes = [
            [[20.0, 40.0], [120.0, 40.0], [120.0, 70.0], [20.0, 70.0]],
            [[-5.0, -2.0], [700.0, -2.0], [700.0, 400.0], [-5.0, 400.0]],
        ]
        rescaled = rescale_boxes(boxes, scale_x=2.0, scale_y=2.0, orig_w=320, orig_h=180)
        self.assertEqual(rescaled[0], [[10.0, 20.0], [60.0, 20.0], [60.0, 35.0], [10.0, 35.0]])
        self.assertEqual(rescaled[1], [[0.0, 0.0], [319.0, 0.0], [319.0, 179.0], [0.0, 179.0]])
        self.assertEqual(rescale_boxes([], 2.0, 2.0, 320, 180), [])

    def test_resolve_inference_params_and_threads(self) -> None:
        self.assertEqual(resolve_cpu_threads(0), 1)
        self.assertEqual(resolve_cpu_threads(3), 3)
        auto_threads = resolve_cpu_threads(None)
        self.assertGreaterEqual(auto_threads, 1)
        self.assertLessEqual(auto_threads, 8)

        ns_std = argparse.Namespace(ui_preset=False, det_db_thresh=None, det_db_box_thresh=None, cpu_threads=None)
        t1, t2, _ = resolve_inference_params(ns_std)
        self.assertEqual((t1, t2), (DEFAULT_DET_DB_THRESH, DEFAULT_DET_DB_BOX_THRESH))

        ns_ui = argparse.Namespace(ui_preset=True, det_db_thresh=None, det_db_box_thresh=None, cpu_threads=2)
        t1, t2, th = resolve_inference_params(ns_ui)
        self.assertEqual((t1, t2, th), (UI_DET_DB_THRESH, UI_DET_DB_BOX_THRESH, 2))

        ns_override = argparse.Namespace(ui_preset=True, det_db_thresh=0.2, det_db_box_thresh=0.5, cpu_threads=4)
        t1, t2, th = resolve_inference_params(ns_override)
        self.assertEqual((t1, t2, th), (0.2, 0.5, 4))

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp)
            self.assertEqual(resolve_rec_image_shape(rec_dir), "3, 48, 320")
            (rec_dir / "inference.yml").write_text(
                "PreProcess:\n  transform_ops:\n  - RecResizeImg:\n      image_shape: [3, 48, 768]\n",
                encoding="utf-8",
            )
            self.assertEqual(resolve_rec_image_shape(rec_dir), "3, 48, 768")

        self.assertEqual(
            resolve_det_geometry_params(argparse.Namespace(ui_preset=False)),
            (DEFAULT_DET_LIMIT_SIDE_LEN, DEFAULT_DET_DB_UNCLIP_RATIO),
        )
        self.assertEqual(
            resolve_det_geometry_params(argparse.Namespace(ui_preset=True)),
            (UI_DET_LIMIT_SIDE_LEN, UI_DET_DB_UNCLIP_RATIO),
        )

        # Verify vertical quad expansion on both 0-deg and 90-deg quads
        horiz = expand_quad_vertically([[10.0, 20.0], [210.0, 20.0], [210.0, 29.0], [10.0, 29.0]], 400, 100)
        self.assertAlmostEqual(float(horiz[0, 1]), 17.5, places=3)
        self.assertAlmostEqual(float(horiz[3, 1]), 31.5, places=3)
        vert = expand_quad_vertically([[50.0, 100.0], [50.0, 10.0], [59.0, 10.0], [59.0, 100.0]], 200, 200)
        self.assertAlmostEqual(float(vert[0, 0]), 47.5, places=3)
        self.assertAlmostEqual(float(vert[3, 0]), 61.5, places=3)

    def test_aspect_ratio_bucketing_isolates_wide_lines_and_preserves_order(self) -> None:
        self.assertEqual(build_aspect_ratio_batches([]), [])

        # Mix short words, medium line, and extreme wide line (wh_ratio ~ 38.6)
        crops = [
            np.zeros((11, 425, 3), dtype=np.uint8),  # idx 0: wide (38.6)
            np.zeros((10, 40, 3), dtype=np.uint8),   # idx 1: short (4.0)
            np.zeros((10, 50, 3), dtype=np.uint8),   # idx 2: short (5.0)
            np.zeros((10, 140, 3), dtype=np.uint8),  # idx 3: medium (14.0)
            np.zeros((10, 30, 3), dtype=np.uint8),   # idx 4: short (3.0)
            np.zeros((10, 45, 3), dtype=np.uint8),   # idx 5: short (4.5)
        ]
        batches = build_aspect_ratio_batches(crops, max_batch_num=4, max_ratio_spread=1.10, max_batch_wh_ratio=8.0)

        # Short crops [4, 1, 5, 2] grouped together; medium [3] isolated; wide [0] isolated
        self.assertEqual(len(batches), 3)
        short_indices = {idx for idx, _ in batches[0]}
        self.assertEqual(short_indices, {1, 2, 4, 5})
        self.assertEqual([idx for idx, _ in batches[1]], [3])
        self.assertEqual([idx for idx, _ in batches[2]], [0])

        rec = _FakeRecognizer()
        results, elapsed = recognize_crops_bucketed(rec, crops, max_batch_num=4)
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(len(results), len(crops))
        self.assertEqual(results[0][0], "crop_425x11")
        self.assertEqual(results[1][0], "crop_40x10")
        self.assertEqual(results[3][0], "crop_140x10")
        self.assertEqual(results[4][0], "crop_30x10")

    def test_draw_predictions_handles_empty_and_rescaled_boxes(self) -> None:
        base = np.zeros((120, 200, 3), dtype=np.uint8)
        vis_empty = draw_predictions(base, [])
        self.assertEqual(vis_empty.shape, base.shape)
        self.assertIsNot(vis_empty, base)

        items = [
            {
                "idx": 1,
                "text": "Привет",
                "score": 0.95,
                "box": [[10.5, 24.5], [90.5, 24.5], [90.5, 44.5], [10.5, 44.5]],
            },
            {
                "idx": 2,
                "text": "edge",
                "score": 0.80,
                "box": [[0.0, 0.0], [40.0, 0.0], [40.0, 12.0], [0.0, 12.0]],
            },
        ]
        vis = draw_predictions(base, items)
        self.assertEqual(vis.shape, base.shape)
        self.assertEqual(vis.dtype, np.uint8)
        self.assertTrue(np.array_equal(base, np.zeros((120, 200, 3), dtype=np.uint8)))
        self.assertGreater(int(vis.sum()), 0)

    def test_run_ocr_ui_preset_upscales_rescales_and_filters(self) -> None:
        im = np.zeros((200, 400, 3), dtype=np.uint8)
        # On 2x upscaled image (800x400), box1 is short (high score 0.91), box2 is wide (low score 0.40)
        det = _FakeDetector(
            [
                [[20.0, 40.0], [100.0, 40.0], [100.0, 60.0], [20.0, 60.0]],
                [[20.0, 100.0], [420.0, 100.0], [420.0, 120.0], [20.0, 120.0]],
            ]
        )
        rec = _FakeRecognizer()
        fake_sys = SimpleNamespace(
            text_detector=det,
            text_recognizer=rec,
            use_angle_cls=False,
            drop_score=0.5,
            args=SimpleNamespace(det_box_type="quad"),
        )
        items, tdict = run_ocr(fake_sys, im, ui_preset=True, rec_batch_num=4, use_gpu=False)
        self.assertEqual(det.seen_shapes, [(400, 800)])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["idx"], 1)
        self.assertEqual(items[0]["box"], [[10.0, 20.0], [50.0, 20.0], [50.0, 30.0], [10.0, 30.0]])
        self.assertIn("det", tdict)
        self.assertIn("rec", tdict)

        empty_sys = SimpleNamespace(
            text_detector=_FakeDetector([]),
            text_recognizer=rec,
            use_angle_cls=False,
            drop_score=0.0,
            args=SimpleNamespace(det_box_type="quad"),
        )
        empty_items, _ = run_ocr(empty_sys, im, ui_preset=False)
        self.assertEqual(empty_items, [])

    def test_resolve_backend_prefers_onnx_when_files_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            det_dir = root / "det"
            rec_dir = root / "rec"
            det_dir.mkdir()
            rec_dir.mkdir()

            self.assertEqual(resolve_backend(det_dir, rec_dir, "auto"), ("paddle", None, None))
            self.assertEqual(resolve_backend(det_dir, rec_dir, "paddle"), ("paddle", None, None))
            with self.assertRaises(FileNotFoundError):
                resolve_backend(det_dir, rec_dir, "onnx")

            det_onnx = det_dir / "det.onnx"
            det_onnx.write_bytes(b"fake")
            # Only det has ONNX -> auto stays on paddle; explicit onnx complains only about rec.
            self.assertEqual(resolve_backend(det_dir, rec_dir, "auto"), ("paddle", None, None))
            with self.assertRaises(FileNotFoundError):
                resolve_backend(det_dir, rec_dir, "onnx")

            rec_onnx = rec_dir / "rec.onnx"
            rec_onnx.write_bytes(b"fake")
            self.assertEqual(find_onnx_model(det_dir, ("det.onnx", "inference.onnx")), det_onnx)
            self.assertEqual(resolve_backend(det_dir, rec_dir, "auto"), ("onnx", det_onnx, rec_onnx))
            self.assertEqual(resolve_backend(det_dir, rec_dir, "onnx"), ("onnx", det_onnx, rec_onnx))
            self.assertEqual(resolve_backend(det_dir, rec_dir, "paddle"), ("paddle", None, None))

            with self.assertRaises(ValueError):
                resolve_backend(det_dir, rec_dir, "unknown")

    def test_build_text_system_onnx_backend_smoke(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            det_dir = root / "det_dir"
            rec_dir = root / "rec_dir"
            det_dir.mkdir()
            rec_dir.mkdir()

            dict_path = root / "dict.txt"
            dict_path.write_text("a\nb\n", encoding="utf-8")
            (rec_dir / "inference.yml").write_text(
                "PreProcess:\n  transform_ops:\n    - RecResizeImg:\n        image_shape: [3, 48, 320]\n",
                encoding="utf-8",
            )

            # Minimal valid dynamic det ONNX model: [N, 3, H, W] -> ReduceMean across C -> [N, 1, H, W]
            det_graph = helper.make_graph(
                [helper.make_node("ReduceMean", inputs=["x"], outputs=["y"], axes=[1], keepdims=1)],
                "det_stub",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, "H", "W"])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 1, "H", "W"])],
            )
            det_model = helper.make_model(det_graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            onnx.save(det_model, str(det_dir / "det.onnx"))

            # Minimal valid dynamic rec ONNX model: [N, 3, 48, W] -> ReduceMean across (C,H) + Transpose/Squeeze? -> Conv/Constant shape [N, 4, 4]
            const_probs = helper.make_tensor(
                "probs",
                TensorProto.FLOAT,
                [1, 4, 4],
                np.tile(np.array([0.05, 0.85, 0.05, 0.05], dtype=np.float32), 4).tolist(),
            )
            rec_graph = helper.make_graph(
                [
                    helper.make_node("Shape", inputs=["x"], outputs=["x_shape"]),
                    helper.make_node("Gather", inputs=["x_shape", "idx0_1d"], outputs=["batch_n_1d"], axis=0),
                    helper.make_node("Concat", inputs=["batch_n_1d", "tail_dims"], outputs=["target_shape"], axis=0),
                    helper.make_node("Expand", inputs=["probs", "target_shape"], outputs=["y"]),
                ],
                "rec_stub",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 48, "W"])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 4, 4])],
                initializer=[
                    const_probs,
                    helper.make_tensor("idx0_1d", TensorProto.INT64, [1], [0]),
                    helper.make_tensor("tail_dims", TensorProto.INT64, [2], [4, 4]),
                ],
            )
            rec_model = helper.make_model(rec_graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            onnx.save(rec_model, str(rec_dir / "rec.onnx"))

            text_sys = build_text_system(
                det_dir=det_dir,
                rec_dir=rec_dir,
                dict_path=dict_path,
                use_gpu=False,
                det_limit_side_len=640,
                det_db_thresh=0.3,
                det_db_box_thresh=0.6,
                drop_score=0.0,
                rec_batch_num=2,
                cpu_threads=1,
                backend="onnx",
            )
            self.assertTrue(text_sys.text_detector.use_onnx)
            self.assertTrue(text_sys.text_recognizer.use_onnx)
            self.assertEqual(text_sys.text_recognizer.rec_image_shape, [3, 48, 320])
            im = np.zeros((128, 128, 3), dtype=np.uint8)
            items, tdict = run_ocr(text_sys, im, ui_preset=False)
            self.assertEqual(items, [])
            self.assertIn("det", tdict)


if __name__ == "__main__":
    unittest.main()
