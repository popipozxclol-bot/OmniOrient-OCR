"""Unit tests for fonts, contrasting colors, 9 sources (incl. game_3d_shapes), quad tracking, PaddleOCR export, and metrics."""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.eval.metrics import aggregate_records, compute_sample_metrics, levenshtein_distance
from src.synth.colors import (
    pick_contrasting_color,
    pick_contrasting_palette,
    pick_muted_ui_color,
    wcag_contrast_ratio,
    wcag_relative_luminance,
)
from src.synth.corpus import (
    STAMPS,
    generate_game_3d_texts,
    generate_long_lines,
    generate_paragraph_doc,
    generate_receipt_doc,
    is_pure_separator,
    load_corpus_bank,
)
from src.synth.degradations import (
    MODIFIER_FUNCTIONS,
    MODIFIER_POOL_BY_SOURCE,
    apply_noise_spec,
    mod_crt_scanlines,
    mod_glare_flash,
    mod_moire_screen_grid,
    project_3d_plane,
    sample_noise_spec,
)
from src.synth.download_fonts import EXCLUDED_FONT_FAMILIES as DL_EXCLUDED_FONT_FAMILIES, inspect_font_capabilities
from src.synth.fetch_corpus import _is_clean_sentence, _is_clean_word
from src.synth.fonts import (
    EXCLUDED_FONT_FAMILIES,
    FontSpec,
    adapt_text_to_font,
    discover_fonts,
    load_pil_font,
)
from src.synth.generate_dataset import BUCKET_WEIGHTS_BY_PROFILE, generate_split
from src.synth.mix_datasets import mix_datasets, parse_input_spec
from src.synth.renderers import (
    ORIENTATION_BUCKETS,
    SOURCE_TYPES,
    SOURCE_WEIGHTS_BY_PROFILE,
    STYLES_BY_SOURCE,
    TrackedLine,
    _boxes_overlap,
    _compose_mixed_orientation,
    _draw_inline_code_line,
    _render_game_3d_shapes_scene,
    _render_messenger_scene,
    _render_terminal_scene,
    _render_web_ui_scene,
    _rotate_img_and_lines,
    _text_width,
    _wrap_text,
    extract_line_crop,
    ordered_det_points,
    render_sample,
)


class TestSynthAndMetrics(unittest.TestCase):
    def test_corpus_and_character_diversity(self) -> None:
        bank = load_corpus_bank()
        self.assertGreater(len(bank.ru_words), 1000)
        self.assertGreater(len(bank.en_words), 1000)
        self.assertGreater(len(bank.ru_sentences), 50)
        self.assertGreater(len(bank.en_sentences), 50)

        rng = random.Random(2026)
        samples = [generate_paragraph_doc(rng).ground_truth for _ in range(30)]
        self.assertEqual(len(set(samples)), 30, "Expected 30 unique generated documents")
        joined = "\n".join(samples)
        self.assertTrue(any("а" <= c <= "я" or c == "ё" for c in joined))
        self.assertTrue(any("a" <= c <= "z" for c in joined))
        self.assertTrue(any(c.isdigit() for c in joined))

        g3_texts = generate_game_3d_texts(rng, count=20)
        self.assertEqual(len(g3_texts), 20)
        self.assertTrue(all(t.strip() for t in g3_texts))

    def test_100_downloaded_fonts_across_20_styles(self) -> None:
        catalog = discover_fonts()
        downloaded_styles = [k for k in catalog.by_style if not k.startswith("sys_")]
        self.assertEqual(len(downloaded_styles), 20)
        downloaded_count = sum(len(catalog.by_style[k]) for k in downloaded_styles)
        self.assertEqual(downloaded_count, 100)

    def test_contrasting_color_never_blends_with_background(self) -> None:
        rng = random.Random(55)
        white = Image.new("RGB", (200, 80), (255, 255, 255))
        black = Image.new("RGB", (200, 80), (8, 8, 12))
        red = Image.new("RGB", (200, 80), (220, 22, 22))
        bimodal = Image.new("RGB", (200, 80), (6, 6, 8))
        ImageDraw.Draw(bimodal).rectangle([(100, 0), (200, 80)], fill=(250, 250, 252))

        multiband = Image.new("RGB", (200, 80), (6, 6, 8))
        md = ImageDraw.Draw(multiband)
        md.rectangle([(50, 0), (100, 80)], fill=(85, 85, 90))
        md.rectangle([(100, 0), (150, 80)], fill=(170, 170, 175))
        md.rectangle([(150, 0), (200, 80)], fill=(248, 248, 252))

        white_picks = set()
        for _ in range(25):
            ch = pick_contrasting_color(white, (20, 10, 180, 70), rng)
            self.assertGreaterEqual(ch.min_luma_diff, 48.0)
            white_picks.add(ch.text_rgb)
        self.assertGreater(len(white_picks), 5, "Expected diverse random contrasting inks on white")

        for _ in range(15):
            ch_b = pick_contrasting_color(black, (20, 10, 180, 70), rng)
            self.assertGreaterEqual(ch_b.min_luma_diff, 48.0)
            ch_r = pick_contrasting_color(red, (20, 10, 180, 70), rng)
            self.assertGreaterEqual(ch_r.min_rgb_dist, 50.0)

        ch_split = pick_contrasting_color(bimodal, (20, 10, 180, 70), rng)
        self.assertTrue(ch_split.min_luma_diff >= 48.0 or ch_split.outline_width >= 1)

        ch_multi = pick_contrasting_color(multiband, (10, 10, 190, 70), rng)
        self.assertGreaterEqual(ch_multi.outline_width, 1)
        self.assertIsNotNone(ch_multi.outline_rgb)

    def test_all_9_sources_and_orientations_render(self) -> None:
        self.assertIn("game_3d_shapes", SOURCE_TYPES)
        self.assertEqual(len(SOURCE_TYPES), 9)
        catalog = discover_fonts()
        rng = random.Random(123)
        for src in SOURCE_TYPES:
            for idx, bucket in enumerate(ORIENTATION_BUCKETS):
                if idx > 1 and src not in ("phone_photo_paper", "game_screenshot", "game_3d_shapes"):
                    continue
                sample = render_sample(catalog, rng, orientation_bucket=bucket, source_type=src)
                self.assertGreater(sample.image.width, 50)
                self.assertGreater(sample.image.height, 50)
                self.assertLessEqual(max(sample.image.size), 1440)
                self.assertTrue(sample.ground_truth.strip())
                self.assertEqual(sample.source_type, src)
                self.assertIn(sample.noise_intensity, ("pristine", "light", "medium", "heavy_combo"))
                self.assertTrue(sample.lines, f"Expected tracked lines for {src}/{bucket}")
                for ln in sample.lines:
                    for x, y in ln.points:
                        self.assertGreaterEqual(x, 0.0)
                        self.assertGreaterEqual(y, 0.0)
                        self.assertLess(x, float(sample.image.width))
                        self.assertLess(y, float(sample.image.height))

    def test_quad_tracking_and_upside_down_crop_preservation(self) -> None:
        # Paint a bright neon asymmetric block inside a black card so we verify exact rotation & upside-down crop.
        card = Image.new("RGB", (320, 160), (10, 10, 14))
        d = ImageDraw.Draw(card)
        # Draw asymmetric 'F'-like marker on top inside box (60, 50, 260, 100)
        d.rectangle([(64, 54), (256, 66)], fill=(250, 230, 40))
        d.rectangle([(64, 54), (80, 96)], fill=(40, 240, 220))
        line = TrackedLine(text="TEST", points=((60.0, 50.0), (260.0, 50.0), (260.0, 100.0), (60.0, 100.0)), kind="both")

        # 0 deg crop keeps yellow bar near top and flag=False
        crop_0, flag_0 = extract_line_crop(card, line.points, pad_x=0.0, pad_y=0.0)
        self.assertFalse(flag_0)
        top_pixel_0 = crop_0.getpixel((crop_0.width // 2, 8))
        self.assertGreater(top_pixel_0[0], 180)

        # 180 deg rotation tracks quad AND keeps yellow bar at bottom of extracted crop (true upside-down, NOT flipped!)
        img_180, lines_180 = _rotate_img_and_lines(card, [line], 180.0, fill_rgb=(10, 10, 14))
        crop_180, flag_180 = extract_line_crop(img_180, lines_180[0].points, pad_x=0.0, pad_y=0.0)
        self.assertTrue(flag_180)
        bot_pixel_180 = crop_180.getpixel((crop_180.width // 2, crop_180.height - 8))
        self.assertGreater(bot_pixel_180[0], 180, "180° crop must remain upside-down rather than auto-flipped")

        # Arbitrary angle 37 deg keeps bright pixels inside the extracted crop
        img_37, lines_37 = _rotate_img_and_lines(card, [line], 37.0, fill_rgb=(10, 10, 14))
        crop_37, _ = extract_line_crop(img_37, lines_37[0].points, pad_x=0.0, pad_y=0.0)
        extrema = crop_37.getextrema()
        self.assertGreater(extrema[0][1], 180)

    def test_3d_projection_and_random_resolutions(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(404)
        sample_img = render_sample(
            catalog, rng, orientation_bucket="upright_0", source_type="game_3d_shapes", forced_intensity="pristine"
        ).image
        proj_rgb = project_3d_plane(sample_img, yaw_deg=22.0, pitch_deg=18.0, roll_deg=11.0, expand=True)
        self.assertEqual(proj_rgb.mode, "RGB")
        proj_rgba = project_3d_plane(
            sample_img.convert("RGBA"), yaw_deg=-20.0, pitch_deg=15.0, roll_deg=102.0, fill_rgb=(0, 0, 0, 0), expand=True
        )
        self.assertEqual(proj_rgba.mode, "RGBA")

        max_sides = set()
        for i in range(12):
            s = render_sample(
                catalog,
                rng,
                orientation_bucket="arbitrary_angle",
                source_type="game_3d_shapes" if i % 2 == 0 else "phone_photo_paper",
            )
            max_sides.add(max(s.image.size))
            self.assertGreaterEqual(max(s.image.size), 380)
            self.assertLessEqual(max(s.image.size), 1440)
        self.assertGreater(len(max_sides), 4, "Expected randomized image resolutions")

    def test_all_noise_modifiers_execute(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(99)
        base = render_sample(
            catalog, rng, orientation_bucket="upright_0", source_type="phone_photo_paper", forced_intensity="pristine"
        ).image
        for mod_name, fn in MODIFIER_FUNCTIONS.items():
            out = fn(base, rng, 0.8, fill_rgb=(240, 240, 240)) if mod_name == "perspective_warp" else fn(base, rng, 0.8)
            self.assertEqual(out.mode, "RGB", f"Modifier {mod_name} did not return RGB")
            self.assertGreater(out.width, 20)

        pristine_spec = sample_noise_spec("web_ui_screenshot", rng, forced_intensity="pristine")
        self.assertEqual(pristine_spec.applied_modifiers, ())
        self.assertIs(apply_noise_spec(base, pristine_spec, rng), base)

    def test_dataset_generation_paddleocr_and_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            out1, out2 = Path(tmp1), Path(tmp2)
            records1, manifest1, det1, rec1 = generate_split(
                split_name="val",
                count=len(SOURCE_TYPES),
                output_dir=out1,
                dataset_prefix="ocr_omniorient",
                rng=random.Random(7),
                stratify_sources=True,
                workers=1,
            )
            records2, manifest2, det2, rec2 = generate_split(
                split_name="val",
                count=len(SOURCE_TYPES),
                output_dir=out2,
                dataset_prefix="ocr_omniorient",
                rng=random.Random(7),
                stratify_sources=True,
                workers=2,
            )
            self.assertEqual(det1, det2, "Expected identical det annotations across workers=1 and workers=2")
            self.assertEqual(rec1, rec2, "Expected identical rec annotations across workers=1 and workers=2")
            self.assertEqual(len(records1), len(SOURCE_TYPES))
            self.assertEqual(len(manifest1), len(SOURCE_TYPES))
            self.assertEqual({m["source_type"] for m in manifest1}, set(SOURCE_TYPES))

            self.assertTrue(det1)
            for line in det1:
                rel, ann_json = line.split("\t", 1)
                img_path = out1 / rel
                self.assertTrue(img_path.exists())
                anns = json.loads(ann_json)
                self.assertTrue(anns)
                with Image.open(img_path) as opened_im:
                    w, h = opened_im.size
                for ann in anns:
                    self.assertTrue(ann["transcription"].strip())
                    pts = ordered_det_points(tuple(tuple(p) for p in ann["points"]))  # type: ignore[arg-type]
                    self.assertEqual(len(pts), 4)
                    for px, py in pts:
                        self.assertGreaterEqual(px, 0)
                        self.assertGreaterEqual(py, 0)
                        self.assertLess(px, w)
                        self.assertLess(py, h)

            self.assertTrue(rec1)
            for rline in rec1:
                rel, label = rline.split("\t", 1)
                self.assertTrue((out1 / rel).exists())
                self.assertTrue(1 <= len(label) <= 64)

            self.assertTrue(any(m["num_upside_down_crops"] > 0 for m in manifest1))
            for rec_row, row in zip(records1, manifest1):
                self.assertEqual(rec_row["messages"][0]["role"], "user")
                self.assertEqual(rec_row["messages"][1]["role"], "assistant")
                self.assertTrue((out1 / row["image_rel_path"]).exists())

    def test_metrics_exact_and_aggregated(self) -> None:
        self.assertEqual(levenshtein_distance("abc", "abc"), 0)
        self.assertEqual(levenshtein_distance("кот", "кит"), 1)
        exact = compute_sample_metrics("Привет\nмир", "Привет\nмир")
        self.assertEqual(exact["cer"], 0.0)
        self.assertEqual(exact["wer"], 0.0)
        self.assertEqual(exact["exact_match"], 1.0)

        summary = aggregate_records(
            [
                {
                    "prediction": "Текст №1",
                    "ground_truth": "Текст №1",
                    "orientation_bucket": "upright_0",
                    "task": "text",
                },
                {
                    "prediction": "Текс №2",
                    "ground_truth": "Текст №2",
                    "orientation_bucket": "upside_down_180",
                    "task": "text",
                },
            ]
        )
        self.assertIn("overall", summary)
        self.assertEqual(summary["bucket:upright_0"]["cer"], 0.0)
        self.assertGreater(summary["bucket:upside_down_180"]["cer"], 0.0)

    def test_extract_line_crop_parity_with_paddleocr(self) -> None:
        paddle_repo = str(Path(__file__).resolve().parents[1] / "third_party" / "PaddleOCR")
        if paddle_repo not in sys.path:
            sys.path.insert(0, paddle_repo)
        import cv2
        from ppocr.postprocess.db_postprocess import DBPostProcess
        from tools.infer.utility import get_rotate_crop_image

        db = DBPostProcess()
        angles = [0, 15, 30, 45, 60, 80, 90, 100, 120, 150, 180, 210, 240, 270, 300, 330]
        for w_box, h_box in ((200, 50), (400, 24), (45, 32)):
            card = Image.new("RGB", (w_box + 120, h_box + 120), (10, 10, 14))
            x0, y0 = 60, 60
            x1, y1 = x0 + w_box, y0 + h_box
            d = ImageDraw.Draw(card)
            # Top yellow stripe + left cyan stripe identify exact reading orientation in crops
            d.rectangle([(x0 + 2, y0 + 2), (x1 - 2, y0 + 7)], fill=(250, 230, 40))
            d.rectangle([(x0 + 2, y0 + 2), (x0 + 7, y1 - 2)], fill=(40, 240, 220))
            line = TrackedLine(
                text="PARITY",
                points=((float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1))),
                kind="both",
            )
            for ang in angles:
                rot_img, rot_lines = _rotate_img_and_lines(card, [line], float(ang), fill_rgb=(10, 10, 14))
                q_np = np.array(rot_lines[0].points, dtype=np.float32)
                mini_box, _ = db.get_mini_boxes(q_np.reshape(-1, 1, 2))
                crop_pp = get_rotate_crop_image(np.array(rot_img), np.array(mini_box, dtype=np.float32))

                crop_ours, is_upside = extract_line_crop(rot_img, rot_lines[0].points, pad_x=0.0, pad_y=0.0)
                ours_arr = np.array(crop_ours, dtype=np.float32)
                pp_resized = cv2.resize(crop_pp, (crop_ours.width, crop_ours.height), interpolation=cv2.INTER_AREA).astype(np.float32)
                diff_same = float(np.mean(np.abs(pp_resized - ours_arr)))
                diff_flip180 = float(np.mean(np.abs(pp_resized[::-1, ::-1] - ours_arr)))
                self.assertLess(
                    diff_same,
                    diff_flip180,
                    f"Orientation mismatch vs PaddleOCR at box={w_box}x{h_box}, angle={ang}",
                )
                self.assertLess(diff_same, 25.0)

                # Verify is_upside_down agrees with where yellow top stripe landed
                ch, cw = ours_arr.shape[:2]
                if cw >= ch:
                    expected_upside = float(ours_arr[-max(2, ch // 4) :, :, 0].mean()) > float(
                        ours_arr[: max(2, ch // 4), :, 0].mean()
                    )
                    self.assertEqual(
                        is_upside,
                        expected_upside,
                        f"is_upside_down wrong at box={w_box}x{h_box}, angle={ang}",
                    )

    def test_long_strings_and_max_rec_len_64(self) -> None:
        dict_path = Path(__file__).resolve().parents[1] / "assets" / "ppocrv5_eslav_dict.txt"
        allowed = set(dict_path.read_text(encoding="utf-8").splitlines()) | {" "}
        rng = random.Random(2027)
        long_lines = generate_long_lines(rng, count=60)
        self.assertEqual(len(long_lines), 60)
        for ln in long_lines:
            self.assertTrue(30 <= len(ln) <= 75, f"Unexpected length {len(ln)}: {ln!r}")
            bad = [c for c in ln if c not in allowed]
            self.assertEqual(bad, [], f"Chars missing from eslav_dict: {bad}")

        with tempfile.TemporaryDirectory() as tmp64, tempfile.TemporaryDirectory() as tmp25:
            _, _, _, rec64 = generate_split(
                split_name="train",
                count=12,
                output_dir=Path(tmp64),
                dataset_prefix="v2",
                rng=random.Random(101),
                stratify_sources=True,
                workers=1,
                max_rec_len=64,
                profile="v2_ui_clean",
            )
            labels64 = [line.split("\t", 1)[1] for line in rec64]
            self.assertTrue(labels64)
            self.assertTrue(all(1 <= len(lbl) <= 64 for lbl in labels64))
            self.assertTrue(
                any(len(lbl) > 25 for lbl in labels64),
                "Expected >25-char recognition crops when max_rec_len=64",
            )

            _, _, _, rec25 = generate_split(
                split_name="train",
                count=6,
                output_dir=Path(tmp25),
                dataset_prefix="v1",
                rng=random.Random(101),
                stratify_sources=True,
                workers=1,
                max_rec_len=25,
            )
            self.assertTrue(all(1 <= len(line.split("\t", 1)[1]) <= 25 for line in rec25))

    def test_ui_realism_small_muted_text_and_detached_icons(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(314)
        muted_dark = pick_muted_ui_color((16, 20, 30), rng, min_luma_diff=43.0, max_luma_diff=55.0)
        luma_dark = 0.299 * muted_dark[0] + 0.587 * muted_dark[1] + 0.114 * muted_dark[2]
        bg_luma_dark = 0.299 * 16 + 0.587 * 20 + 0.114 * 30
        self.assertGreaterEqual(abs(luma_dark - bg_luma_dark), 41.0)
        self.assertGreaterEqual(wcag_contrast_ratio(muted_dark, (16, 20, 30)), 3.2)

        muted_light = pick_muted_ui_color((252, 252, 250), rng, min_luma_diff=43.0, max_luma_diff=55.0)
        luma_light = 0.299 * muted_light[0] + 0.587 * muted_light[1] + 0.114 * muted_light[2]
        bg_luma_light = 0.299 * 252 + 0.587 * 252 + 0.114 * 250
        self.assertGreaterEqual(abs(bg_luma_light - luma_light), 41.0)
        self.assertGreaterEqual(wcag_contrast_ratio(muted_light, (252, 252, 250)), 3.2)

        small_heights_seen = 0
        dark_bg_seen = 0
        light_bg_seen = 0
        detached_icon_seen = 0
        for i in range(18):
            if i % 2 == 0:
                im, _, _, tracked, _ = _render_web_ui_scene(
                    catalog, rng, STYLES_BY_SOURCE["web_ui_screenshot"], force_task="text"
                )
            else:
                im, _, tracked, _ = _render_terminal_scene(
                    catalog, rng, STYLES_BY_SOURCE["terminal_ide_screenshot"]
                )
            corner = im.getpixel((6, 6))
            corner_luma = 0.299 * corner[0] + 0.587 * corner[1] + 0.114 * corner[2]
            if corner_luma < 100.0:
                dark_bg_seen += 1
            else:
                light_bg_seen += 1

            boxes = [
                (ln.points[0][0], ln.points[0][1], ln.points[2][0], ln.points[2][1])
                for ln in tracked
                if ln.kind in ("det", "both")
            ]
            if any((b[3] - b[1]) <= 21.0 for b in boxes):
                small_heights_seen += 1
            for b in boxes:
                self.assertGreaterEqual(b[0], 0.0)
                self.assertGreaterEqual(b[1], 0.0)
                self.assertLessEqual(b[2], float(im.width))
                self.assertLessEqual(b[3], float(im.height))
                # Check whether a detached icon sits 4-20px left of a short label box (outside the det box)
                bx0, by0, bx1, by1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                if bx0 >= 24 and (by1 - by0) <= 24:
                    bg_sample = im.getpixel((max(0, bx0 - 2), min(im.height - 1, by0)))
                    strip = im.crop((max(0, bx0 - 20), max(0, by0), max(1, bx0 - 2), min(im.height, by1)))
                    px_iter = strip.get_flattened_data() if hasattr(strip, "get_flattened_data") else strip.getdata()
                    if any(
                        abs(p[0] - bg_sample[0]) + abs(p[1] - bg_sample[1]) + abs(p[2] - bg_sample[2]) > 35
                        for p in px_iter
                    ):
                        detached_icon_seen += 1
            for a_i in range(len(boxes)):
                for b_i in range(a_i + 1, len(boxes)):
                    ax0, ay0, ax1, ay1 = boxes[a_i]
                    bx0, by0, bx1, by1 = boxes[b_i]
                    self.assertTrue(
                        ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0,
                        f"Overlapping boxes in UI render #{i}: {boxes[a_i]} vs {boxes[b_i]}",
                    )

        self.assertGreater(dark_bg_seen, 2)
        self.assertGreater(light_bg_seen, 2)
        self.assertGreater(small_heights_seen, 10, "Expected frequent legible 13-16px UI labels")
        self.assertGreater(detached_icon_seen, 10, "Expected detached vector icons left of UI labels")

    def test_profile_v2_ui_clean_and_mix_datasets(self) -> None:
        # Verify Windows drive letter parsing in parse_input_spec
        self.assertEqual(parse_input_spec(r"C:\data\synth_v1:0.35"), (Path(r"C:\data\synth_v1"), 0.35))
        self.assertEqual(parse_input_spec(r"D:\data\synth_v2"), (Path(r"D:\data\synth_v2"), 1.0))

        rng = random.Random(888)
        w_v2 = SOURCE_WEIGHTS_BY_PROFILE["v2_ui_clean"]
        src_counts: Counter[str] = Counter()
        int_counts: Counter[str] = Counter()
        n_draws = 1500
        for _ in range(n_draws):
            st = rng.choices(list(w_v2.keys()), weights=list(w_v2.values()), k=1)[0]
            spec = sample_noise_spec(st, rng, profile="v2_ui_clean")
            src_counts[st] += 1
            int_counts[spec.intensity] += 1

        clean_ui_share = (
            src_counts["web_ui_screenshot"]
            + src_counts["terminal_ide_screenshot"]
            + src_counts["clean_scan_doc"]
            + src_counts["messenger_social_card"]
        ) / n_draws
        pristine_light_share = (int_counts["pristine"] + int_counts["light"]) / n_draws
        heavy_share = int_counts["heavy_combo"] / n_draws
        self.assertGreater(clean_ui_share, 0.65)
        self.assertTrue(0.65 <= pristine_light_share <= 0.76, f"Got pristine+light={pristine_light_share:.3f}")
        self.assertTrue(0.05 <= heavy_share <= 0.095, f"Got heavy={heavy_share:.3f}")

        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2, tempfile.TemporaryDirectory() as tmix:
            d1, d2, out_mix = Path(td1), Path(td2), Path(tmix)
            _, m1_tr, det1_tr, rec1_tr = generate_split(
                "train", 5, d1, "v1", random.Random(11), workers=1, max_rec_len=25, profile="balanced"
            )
            _, m1_va, det1_va, rec1_va = generate_split(
                "val", 5, d1, "v1", random.Random(12), stratify_sources=True, workers=1, max_rec_len=25, profile="balanced"
            )
            (d1 / "det_train.txt").write_text("\n".join(det1_tr) + "\n", encoding="utf-8")
            (d1 / "det_val.txt").write_text("\n".join(det1_va) + "\n", encoding="utf-8")
            (d1 / "rec_train.txt").write_text("\n".join(rec1_tr) + "\n", encoding="utf-8")
            (d1 / "rec_val.txt").write_text("\n".join(rec1_va) + "\n", encoding="utf-8")
            (d1 / "eslav_dict.txt").write_text("a\nb\n", encoding="utf-8")

            _, m2_tr, det2_tr, rec2_tr = generate_split(
                "train", 20, d2, "v2", random.Random(21), workers=1, max_rec_len=64, profile="v2_ui_clean"
            )
            _, m2_va, det2_va, rec2_va = generate_split(
                "val", 5, d2, "v2", random.Random(22), stratify_sources=True, workers=1, max_rec_len=64, profile="v2_ui_clean"
            )
            (d2 / "det_train.txt").write_text("\n".join(det2_tr) + "\n", encoding="utf-8")
            (d2 / "det_val.txt").write_text("\n".join(det2_va) + "\n", encoding="utf-8")
            (d2 / "rec_train.txt").write_text("\n".join(rec2_tr) + "\n", encoding="utf-8")
            (d2 / "rec_val.txt").write_text("\n".join(rec2_va) + "\n", encoding="utf-8")

            self.assertEqual({r["orientation_bucket"] for r in m2_tr}, set(ORIENTATION_BUCKETS))
            with (d1 / "eval_manifest.jsonl").open("w", encoding="utf-8") as fh:
                for row in [*m1_tr, *m1_va]:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            with (d2 / "eval_manifest.jsonl").open("w", encoding="utf-8") as fh:
                for row in [*m2_tr, *m2_va]:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            d1_det_before = (d1 / "det_train.txt").read_text(encoding="utf-8")
            d2_rec_before = (d2 / "rec_train.txt").read_text(encoding="utf-8")

            stats = mix_datasets(
                inputs=[(d1, 0.3), (d2, 0.7)],
                out_dir=out_mix,
                train_count=10,
                val_count=5,
                max_rec_len=64,
                seed=42,
            )
            self.assertEqual(stats["train_images"], 10)
            self.assertEqual(stats["val_images"], 5)
            self.assertTrue((out_mix / "eslav_dict.txt").exists())
            self.assertTrue((out_mix / "eval_manifest.jsonl").exists())
            self.assertEqual(len((out_mix / "det_train.txt").read_text(encoding="utf-8").splitlines()), 10)
            self.assertEqual(len((out_mix / "det_val.txt").read_text(encoding="utf-8").splitlines()), 5)
            for rline in (out_mix / "rec_train.txt").read_text(encoding="utf-8").splitlines():
                rel, lbl = rline.split("\t", 1)
                self.assertTrue((out_mix / rel).exists())
                self.assertTrue(1 <= len(lbl) <= 64)
            # Sources remain strictly unmodified
            self.assertEqual((d1 / "det_train.txt").read_text(encoding="utf-8"), d1_det_before)
            self.assertEqual((d2 / "rec_train.txt").read_text(encoding="utf-8"), d2_rec_before)

    def test_wcag_contrast_and_muted_legibility(self) -> None:
        self.assertAlmostEqual(wcag_relative_luminance((0, 0, 0)), 0.0, places=5)
        self.assertAlmostEqual(wcag_relative_luminance((255, 255, 255)), 1.0, places=5)
        self.assertAlmostEqual(wcag_contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=3)

        rng = random.Random(901)
        white = Image.new("RGB", (200, 80), (255, 255, 255))
        dark = Image.new("RGB", (200, 80), (18, 22, 30))
        for _ in range(30):
            ch_w = pick_contrasting_color(white, (10, 10, 190, 70), rng)
            self.assertGreaterEqual(wcag_contrast_ratio(ch_w.text_rgb, (255, 255, 255)), 3.2)
            self.assertGreaterEqual(ch_w.min_cr, 3.2)
            self.assertGreaterEqual(ch_w.min_luma_diff, 55.0)
            ch_d = pick_contrasting_color(dark, (10, 10, 190, 70), rng)
            self.assertGreaterEqual(wcag_contrast_ratio(ch_d.text_rgb, (18, 22, 30)), 3.2)

        for bg in ((255, 255, 255), (246, 242, 232), (16, 20, 30), (128, 128, 128)):
            pal = pick_contrasting_palette(bg, rng, count=3)
            for fg in pal:
                self.assertGreaterEqual(wcag_contrast_ratio(fg, bg), 3.2)
            muted = pick_muted_ui_color(bg, rng)
            self.assertGreaterEqual(wcag_contrast_ratio(muted, bg), 3.2)

    def test_full_cyrillic_font_validation_and_variable_weights(self) -> None:
        manifest_path = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_downloaded"], 100)
        self.assertEqual(manifest["failed"], [])
        by_fam = {e["family"]: e for e in manifest["fonts"]}

        self.assertEqual(EXCLUDED_FONT_FAMILIES, DL_EXCLUDED_FONT_FAMILIES)
        for fam in ("Rubik Pixels", "Pixelify Sans", "Rubik Broken Fax"):
            self.assertIn(fam, EXCLUDED_FONT_FAMILIES)

        self.assertNotIn("Pixelify Sans", by_fam)
        self.assertNotIn("Rubik Pixels", by_fam)
        self.assertIn("Rubik Mono One", by_fam)
        self.assertFalse((manifest_path.parent / "16_pixel_retro_game" / "RubikPixels-Regular.ttf").exists())
        self.assertFalse(by_fam["Amatic SC"]["has_lowercase"])
        self.assertFalse(by_fam["Ruslan Display"]["has_lowercase"])
        self.assertTrue(by_fam["Nunito Sans"]["is_variable"])

        for fam in ("Open Sans", "Roboto", "IBM Plex Sans", "Noto Serif", "Merriweather", "Martian Mono", "Tektur"):
            entry = by_fam[fam]
            low_f = entry["file"].lower()
            self.assertFalse(
                any(t in low_f for t in ("condensed", "narrow", "expanded")),
                f"Expected non-condensed primary for {fam}, got {entry['file']}",
            )
            self.assertIn("bold_file", entry)

        fonts_root = manifest_path.parent
        for entry in manifest["fonts"]:
            caps = inspect_font_capabilities(fonts_root / entry["file"])
            self.assertIsNotNone(caps, f"Font capability probe failed for {entry['family']}")
            # Explicit verification of О, П, З != Э
            f = ImageFont.truetype(str(fonts_root / entry["file"]), size=28)
            m_o, m_p = bytes(f.getmask("О")), bytes(f.getmask("П"))
            m_z, m_e = bytes(f.getmask("З")), bytes(f.getmask("Э"))
            self.assertTrue(f.getmask("О").size[0] > 0 and f.getmask("П").size[0] > 0)
            self.assertNotEqual(m_o, m_p, f"О==П in {entry['family']}")
            self.assertNotEqual(m_z, m_e, f"З==Э in {entry['family']}")

        catalog = discover_fonts()
        pixel_and_aged = catalog.fonts_for_styles(("16_pixel_retro_game", "19_aged_distressed"))
        pixel_fams = {s.family for s in pixel_and_aged}
        self.assertIn("Rubik Mono One", pixel_fams)
        self.assertTrue(pixel_fams.isdisjoint(EXCLUDED_FONT_FAMILIES))
        nunito = next(s for s in catalog.all_fonts if s.family == "Nunito Sans")
        rng = random.Random(17)
        vf_reg = load_pil_font(nunito, 22, rng=rng, prefer_bold=False)
        vf_bold = load_pil_font(nunito, 22, rng=rng, prefer_bold=True)
        # Weight axis must be >= 400 (never hairline default 200) and bold >= 600
        self.assertGreaterEqual(vf_reg.get_variation_axes()[0]["minimum"], 200)
        self.assertNotEqual(bytes(vf_reg.getmask("Ж")), bytes(ImageFont.truetype(str(nunito.path), size=22).getmask("Ж")))
        self.assertNotEqual(bytes(vf_bold.getmask("Ж")), bytes(ImageFont.truetype(str(nunito.path), size=22).getmask("Ж")))

        roboto = next(s for s in catalog.all_fonts if s.family == "Roboto")
        self.assertIsNotNone(roboto.bold_path)
        rf_bold = load_pil_font(roboto, 22, rng=rng, prefer_bold=True)
        rf_reg = load_pil_font(roboto, 22, rng=rng, prefer_bold=False)
        self.assertNotEqual(bytes(rf_bold.getmask("Ж")), bytes(rf_reg.getmask("Ж")))

    def test_adapt_text_to_font_order_and_backtick_guard(self) -> None:
        catalog = discover_fonts()
        ruslan = next(s for s in catalog.all_fonts if s.family == "Ruslan Display")
        f_ruslan = load_pil_font(ruslan, 24)
        sample = "Цена: 150 ₽, № 5, 10 € — 20° × 2 • → … «тест» @user"
        adapted = adapt_text_to_font(sample, ruslan, f_ruslan)
        self.assertFalse(any("a" <= c <= "z" or "а" <= c <= "я" or c == "ё" for c in adapted), adapted)
        self.assertIn("РУБ.", adapted)
        self.assertIn("№" if ruslan.has_numero else "#", adapted)

        # Synthetic font mock with anomalous wide backtick (> 2.2 * size) and missing №
        class _FakeWideBacktickFont:
            size = 20

            def getmask(self, ch: str):
                class _Mask:
                    def __init__(self, w: int, h: int, val: int):
                        self.size = (w, h)
                        self._b = bytes([val] * max(1, w * h))

                    def __bytes__(self):
                        return self._b

                if ch == "\uffff":
                    return _Mask(10, 12, 255)
                if ch == "`":
                    return _Mask(48, 12, 255)
                return _Mask(10, 12, 200)

            def getlength(self, ch: str) -> float:
                return 52.0 if ch == "`" else 10.0

        dummy_spec = FontSpec(
            path=Path("dummy.ttf"),
            style="test",
            family="Dummy",
            has_ruble=False,
            has_numero=False,
            has_lowercase=False,
        )
        out_bt = adapt_text_to_font("Тест № 7 `code` 50 ₽", dummy_spec, _FakeWideBacktickFont())  # type: ignore[arg-type]
        self.assertNotIn("`", out_bt)
        self.assertIn("# 7", out_bt)
        self.assertIn("'CODE'", out_bt)
        self.assertIn("РУБ.", out_bt)

    def test_receipt_no_separator_gt_and_monochrome_ink(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(515)
        sep_re = re.compile(r"^[-=.*_•—·\s]{2,}$")
        for _ in range(25):
            rd = generate_receipt_doc(rng)
            for ln in [rd.title, *rd.lines]:
                self.assertFalse(is_pure_separator(ln), f"Separator emitted in receipt corpus: {ln!r}")
                self.assertIsNone(sep_re.match(ln.strip()))

            sample = render_sample(
                catalog, rng, orientation_bucket="upright_0", source_type="receipt_thermal_label", forced_intensity="pristine"
            )
            for ln in sample.ground_truth.splitlines():
                if ln.strip():
                    self.assertIsNone(sep_re.match(ln.strip()), f"Separator in receipt GT: {ln!r}")
            for tr in sample.lines:
                self.assertIsNone(sep_re.match(tr.text.strip()), f"Separator in receipt TrackedLine: {tr.text!r}")

    def test_vectorized_degradations_speed_and_digital_pools(self) -> None:
        for digital_src in ("web_ui_screenshot", "terminal_ide_screenshot", "game_screenshot"):
            pool = MODIFIER_POOL_BY_SOURCE[digital_src]
            self.assertNotIn("lens_vignette", pool)
            self.assertNotIn("defocus_blur", pool)
            self.assertIn("subpixel_cleartype", pool)
        self.assertNotIn("crt_scanlines", MODIFIER_POOL_BY_SOURCE["terminal_ide_screenshot"])

        rng = random.Random(77)
        img = Image.new("RGB", (800, 600), (225, 228, 232))
        ImageDraw.Draw(img).rectangle([(40, 40), (300, 90)], fill=(15, 18, 24))
        # Warmup
        mod_moire_screen_grid(img, rng, 0.8)
        mod_crt_scanlines(img, rng, 0.8)

        t0 = time.perf_counter()
        for _ in range(10):
            out_m = mod_moire_screen_grid(img, rng, 1.0)
        ms_moire = (time.perf_counter() - t0) * 100.0
        t0 = time.perf_counter()
        for _ in range(10):
            out_c = mod_crt_scanlines(img, rng, 1.0)
        ms_crt = (time.perf_counter() - t0) * 100.0

        self.assertLess(ms_moire, 35.0, f"moire too slow: {ms_moire:.2f} ms/img")
        self.assertLess(ms_crt, 25.0, f"crt_scanlines too slow: {ms_crt:.2f} ms/img")
        self.assertEqual(out_m.size, img.size)
        self.assertEqual(out_c.size, img.size)
        # Verify glare_flash keeps underlying dark text legible (CR >= 4.5 against white)
        glared = mod_glare_flash(img, rng, 1.0)
        dark_px = glared.getpixel((100, 65))
        white_px = glared.getpixel((700, 500))
        self.assertGreaterEqual(wcag_contrast_ratio(dark_px, white_px), 4.5)

    def test_corpus_hygiene_mixed_orientation_rec_val_shuffle_and_notebook(self) -> None:
        corpus_dir = Path(__file__).resolve().parents[1] / "assets" / "corpus"
        for fname, lang in (("en_words.txt", "en"), ("ru_words.txt", "ru")):
            words = [w.strip() for w in (corpus_dir / fname).read_text(encoding="utf-8").splitlines() if w.strip()]
            dirty = [w for w in words if not _is_clean_word(w, lang)]
            self.assertEqual(dirty, [], f"Unclean words remaining in {fname}: {dirty[:10]}")
        for fname, lang in (("en_sentences.txt", "en"), ("ru_sentences.txt", "ru")):
            sents = [s.strip() for s in (corpus_dir / fname).read_text(encoding="utf-8").splitlines() if s.strip()]
            dirty_s = [s for s in sents if not _is_clean_sentence(s, lang)]
            self.assertEqual(dirty_s, [], f"Unclean sentences remaining in {fname}: {dirty_s[:5]}")

        for bad_ru in ("гитлер", "геббельс", "террорист", "нацист", "фашист", "холокост", "геноцид", "свастика"):
            self.assertFalse(_is_clean_word(bad_ru, "ru"), f"Expected blocked RU word: {bad_ru}")
        for bad_en in ("hitler", "goebbels", "fascist", "nazi", "isis", "terrorist", "holocaust", "genocide", "swastika"):
            self.assertFalse(_is_clean_word(bad_en, "en"), f"Expected blocked EN word: {bad_en}")
        for safe_ru in ("национальный", "нация", "комбинация"):
            self.assertTrue(_is_clean_word(safe_ru, "ru"), f"False positive on benign RU word: {safe_ru}")
        for safe_en in ("crisis", "territory", "analysis"):
            self.assertTrue(_is_clean_word(safe_en, "en"), f"False positive on benign EN word: {safe_en}")

        self.assertGreater(BUCKET_WEIGHTS_BY_PROFILE["v2_ui_clean"]["upside_down_180"], 0.20)
        catalog = discover_fonts()
        rng = random.Random(606)
        for src in ("terminal_ide_screenshot", "web_ui_screenshot", "messenger_social_card", "receipt_thermal_label", "game_screenshot"):
            s = render_sample(catalog, rng, orientation_bucket="mixed_orientation", source_type=src)
            self.assertEqual(s.source_type, src)
            self.assertTrue(s.lines)
            if src == "terminal_ide_screenshot":
                mono_fams = {f.family for f in catalog.fonts_for_styles(STYLES_BY_SOURCE[src])}
                self.assertTrue(any(fam in mono_fams for fam in s.font_families), f"Got non-terminal fonts: {s.font_families}")

        # Verify rec_val shuffling across scenes in generate_split("val")
        with tempfile.TemporaryDirectory() as td:
            _, _, _, rec_val = generate_split(
                "val", count=18, output_dir=Path(td), dataset_prefix="shuf", rng=random.Random(99), stratify_sources=True, workers=1
            )
            parent_ids = [r.split("\t", 1)[0].rsplit("_L", 1)[0] for r in rec_val]
            # Shuffled rec_val should NOT be strictly monotonic grouped by parent_id
            transitions = sum(1 for a, b in zip(parent_ids, parent_ids[1:]) if a != b)
            self.assertGreater(transitions, len(set(parent_ids)), "Expected rec_val crops shuffled across val scenes")

        # Verify Kaggle notebook invariants (incl. OMNI_REC_WIDTH=768, OMNI_STAGE, OMNI_SKIP_BASELINE)
        nb_path = Path(__file__).resolve().parents[1] / "kaggle" / "train" / "train_ocr_omniorient.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        self.assertIn("11.2 * 3600", nb_text)
        self.assertIn("0.00025", nb_text)
        self.assertIn("WARM_START_REC", nb_text)
        self.assertIn("OMNI_REC_WIDTH", nb_text)
        self.assertIn("768", nb_text)
        self.assertIn("OMNI_STAGE", nb_text)
        self.assertIn("OMNI_SKIP_BASELINE", nb_text)
        self.assertIn("det_eval_baseline.json", nb_text)
        self.assertIn("((24, 0.00025), (16, 0.00018), (12, 0.00012))", nb_text)
        self.assertNotIn('op["MakeShrinkMap"]["total_epoch"] = det_epochs', nb_text)
        self.assertNotIn('op["MakeBorderMap"]["total_epoch"] = det_epochs', nb_text)

        from kaggle.build_notebook import build_notebook

        with tempfile.TemporaryDirectory() as td:
            rec_nb = Path(td) / "rec_only.ipynb"
            build_notebook(rec_nb, default_stage="rec", rec_width=768, skip_baseline=True)
            rec_nb_text = rec_nb.read_text(encoding="utf-8")
            self.assertIn('os.environ.get(\\"OMNI_STAGE\\", \\"rec\\")', rec_nb_text)
            self.assertIn('os.environ.get(\\"OMNI_SKIP_BASELINE\\", \\"1\\")', rec_nb_text)
            self.assertIn("resolve_rec_image_shape", rec_nb_text)

    def test_wrap_text_unbreakable_paths_and_terminal_no_overflow(self) -> None:
        catalog = discover_fonts()
        mono_spec = catalog.fonts_for_styles(("11_code_mono",))[0]
        mono_font = load_pil_font(mono_spec, 18)
        draw = ImageDraw.Draw(Image.new("RGB", (600, 80)))

        max_w = 320
        for sample_path in (
            '  "config_path": "C:\\Users\\operator\\projects\\henceforth\\sub_module\\alpha_beta_config_v2.json",',
            '  "endpoint": "/api/v2/services/henceforth/items?limit=64&offset=128&tag=alpha_beta",',
            "superlongunbreakableidentifierwithoutanydelimitersatall0123456789abcdef",
        ):
            wrapped = _wrap_text(draw, sample_path, mono_font, max_w)
            self.assertGreater(len(wrapped), 1)
            for wl in wrapped:
                self.assertLessEqual(_text_width(draw, wl, mono_font), max_w, f"Wrapped line overflowed: {wl!r}")
            self.assertEqual("".join(wrapped).replace(" ", ""), sample_path.replace(" ", ""))

        rng = random.Random(2028)
        for _ in range(16):
            im, _, tracked, _ = _render_terminal_scene(catalog, rng, STYLES_BY_SOURCE["terminal_ide_screenshot"])
            for ln in tracked:
                rx = max(p[0] for p in ln.points)
                ly0 = min(p[1] for p in ln.points)
                ly1 = max(p[1] for p in ln.points)
                self.assertLess(rx, float(im.width - 1))
                if ly0 >= 68.0 and ly1 <= float(im.height - 32):
                    self.assertLess(rx, float(im.width - 16), f"Line {ln.text!r} touched minimap at x={rx}")

    def test_mixed_orientation_stamp_collision_and_reflect_rotation(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(4242)
        stamps_seen = 0
        for _ in range(30):
            _, _, tracked, _ = _compose_mixed_orientation(catalog, rng, "clean_scan_doc")
            det_lines = [ln for ln in tracked if ln.kind in ("det", "both")]
            if det_lines and any(st in det_lines[-1].text for st in STAMPS):
                stamps_seen += 1
                sb = (
                    min(p[0] for p in det_lines[-1].points),
                    min(p[1] for p in det_lines[-1].points),
                    max(p[0] for p in det_lines[-1].points),
                    max(p[1] for p in det_lines[-1].points),
                )
                for other in det_lines[:-1]:
                    ob = (
                        min(p[0] for p in other.points),
                        min(p[1] for p in other.points),
                        max(p[0] for p in other.points),
                        max(p[1] for p in other.points),
                    )
                    self.assertFalse(_boxes_overlap(sb, ob, pad=0), f"Stamp {det_lines[-1].text!r} overlapped {other.text!r}")
        self.assertGreater(stamps_seen, 0)

        # Verify border_mode='reflect' fills corners smoothly instead of a uniform flat constant color
        grad = Image.new("RGB", (180, 120))
        gd = ImageDraw.Draw(grad)
        for y in range(120):
            gd.line([(0, y), (180, y)], fill=(int(y * 2), 80, 240 - y))
        line = TrackedLine(text="R", points=((40.0, 40.0), (140.0, 40.0), (140.0, 80.0), (40.0, 80.0)), kind="both")
        rot_reflect, _ = _rotate_img_and_lines(grad, [line], 32.0, fill_rgb=(0, 0, 0), border_mode="reflect")
        corner_patches = {rot_reflect.getpixel((0, 0)), rot_reflect.getpixel((rot_reflect.width - 1, rot_reflect.height - 1))}
        self.assertNotIn((0, 0, 0), corner_patches)
        self.assertNotEqual(rot_reflect.getpixel((2, 2)), rot_reflect.getpixel((rot_reflect.width - 3, rot_reflect.height - 3)))

    def test_inline_code_pill_tight_punctuation_spacing(self) -> None:
        catalog = discover_fonts()
        rng = random.Random(777)
        body_font = load_pil_font(catalog.fonts_for_styles(("01_ui_grotesk",))[0], 18)
        mono_font = load_pil_font(catalog.fonts_for_styles(("11_code_mono",))[0], 17)

        im_tight = Image.new("RGB", (400, 60), (255, 255, 255))
        d_tight = ImageDraw.Draw(im_tight)
        tr_tight: list[TrackedLine] = []
        gt = _draw_inline_code_line(
            im_tight,
            d_tight,
            (20, 14),
            [("в ", False), ("RecAug", True), (": 0.15", False)],
            body_font,
            mono_font,
            rng,
            tr_tight,
            bg_rgb=(255, 255, 255),
            pill_bg=(240, 242, 246),
            pill_border=(200, 205, 212),
            preferred_rgb=(16, 18, 22),
        )
        self.assertEqual(gt, "в RecAug: 0.15")
        self.assertEqual(len(tr_tight), 1)
        tight_w = tr_tight[0].points[1][0] - tr_tight[0].points[0][0]

        im_spaced = Image.new("RGB", (400, 60), (255, 255, 255))
        d_spaced = ImageDraw.Draw(im_spaced)
        tr_spaced: list[TrackedLine] = []
        _draw_inline_code_line(
            im_spaced,
            d_spaced,
            (20, 14),
            [("в ", False), ("RecAug", True), (" : 0.15", False)],
            body_font,
            mono_font,
            rng,
            tr_spaced,
            bg_rgb=(255, 255, 255),
            pill_bg=(240, 242, 246),
            pill_border=(200, 205, 212),
            preferred_rgb=(16, 18, 22),
        )
        spaced_w = tr_spaced[0].points[1][0] - tr_spaced[0].points[0][0]
        # Tight punctuation avoids BOTH the space character width and the +4.0 trailing pill gap
        space_px = float(d_tight.textlength(" ", font=body_font))
        self.assertGreaterEqual(spaced_w - tight_w, space_px + 3.5)

    def test_upside_down_dup_prob_in_mix_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as src_td, tempfile.TemporaryDirectory() as mix_td:
            src_dir, out_dir = Path(src_td), Path(mix_td)
            (src_dir / "eslav_dict.txt").write_text("A\nB\n", encoding="utf-8")

            det_tr, rec_tr, det_va, rec_va, man_rows = [], [], [], [], []
            for split, bkt, n_ud, det_lst, rec_lst in (
                ("train", "upright_0", 0, det_tr, rec_tr),
                ("train", "upside_down_180", 1, det_tr, rec_tr),
                ("val", "upright_0", 0, det_va, rec_va),
            ):
                idx = len(det_lst)
                stem = f"{split}_{idx:05d}"
                img_rel = f"images/{split}/{stem}.png"
                crop_rel = f"rec_images/{split}/{stem}_L000.png"
                (src_dir / img_rel).parent.mkdir(parents=True, exist_ok=True)
                (src_dir / crop_rel).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (120, 60), (240, 240, 240)).save(src_dir / img_rel)
                crop_im = Image.new("RGB", (80, 24), (255, 255, 255))
                ImageDraw.Draw(crop_im).rectangle([(4, 2), (76, 8)], fill=(20, 40, 220))
                crop_im.save(src_dir / crop_rel)

                lbl = f"LBL_{stem}"
                det_lst.append(f'{img_rel}\t[{{"transcription": "{lbl}", "points": [[10,10],[90,10],[90,34],[10,34]]}}]')
                rec_lst.append(f"{crop_rel}\t{lbl}")
                man_rows.append(
                    {
                        "id": stem,
                        "split": split,
                        "source_type": "clean_scan_doc",
                        "orientation_bucket": bkt,
                        "angle_deg": 0.0 if n_ud == 0 else 180.0,
                        "image_rel_path": img_rel,
                        "num_rec_crops": 1,
                        "num_upside_down_crops": n_ud,
                    }
                )

            (src_dir / "det_train.txt").write_text("\n".join(det_tr) + "\n", encoding="utf-8")
            (src_dir / "rec_train.txt").write_text("\n".join(rec_tr) + "\n", encoding="utf-8")
            (src_dir / "det_val.txt").write_text("\n".join(det_va) + "\n", encoding="utf-8")
            (src_dir / "rec_val.txt").write_text("\n".join(rec_va) + "\n", encoding="utf-8")
            (src_dir / "eval_manifest.jsonl").write_text(
                "\n".join(json.dumps(r) for r in man_rows) + "\n", encoding="utf-8"
            )

            stats = mix_datasets(
                inputs=[(src_dir, 1.0)],
                out_dir=out_dir,
                train_count=2,
                val_count=1,
                seed=7,
                upside_down_dup_prob=1.0,
            )
            self.assertEqual(stats["upside_down_dups"], 1)
            self.assertEqual(stats["train_rec_crops"], 3)
            self.assertEqual(stats["val_rec_crops"], 1)

            mixed_rec_tr = (out_dir / "rec_train.txt").read_text(encoding="utf-8").splitlines()
            ud_lines = [ln for ln in mixed_rec_tr if "_UD." in ln.split("\t", 1)[0]]
            self.assertEqual(len(ud_lines), 1)
            ud_rel, ud_lbl = ud_lines[0].split("\t", 1)
            orig_rel = ud_rel.replace("_UD.", ".")
            self.assertIn(f"{orig_rel}\t{ud_lbl}", mixed_rec_tr)

            # Verify the *_UD crop was rotated 180 deg (blue top stripe moved to bottom)
            with Image.open(out_dir / ud_rel) as ud_im:
                top_px = ud_im.getpixel((40, 5))
                bot_px = ud_im.getpixel((40, ud_im.height - 5))
                self.assertGreater(top_px[0], 200)
                self.assertLess(bot_px[0], 100)
                self.assertGreater(bot_px[2] - bot_px[0], 150)

            self.assertNotIn("_UD", (out_dir / "rec_val.txt").read_text(encoding="utf-8"))
            self.assertNotIn("_UD", (out_dir / "det_train.txt").read_text(encoding="utf-8"))
            self.assertNotIn("_UD", (out_dir / "det_val.txt").read_text(encoding="utf-8"))

    def test_game3d_no_corner_mirror_text_and_compact_messenger_header(self) -> None:
        catalog = discover_fonts()

        # 1. Verify compact messenger headers never collide with action icons (w - 68) or right edge
        for seed in (11003, 101, 202, 303, 404, 505, 606, 707, 808, 909):
            rng = random.Random(seed)
            im, gt, tracked, _ = _render_messenger_scene(
                catalog, rng, STYLES_BY_SOURCE["messenger_social_card"], compact=True
            )
            self.assertTrue(gt.strip())
            for ln in tracked:
                max_x = max(p[0] for p in ln.points)
                min_y = min(p[1] for p in ln.points)
                self.assertLessEqual(max_x, float(im.width - 8), f"Line overflowed width={im.width}: {ln.text!r}")
                if min_y < 54.0:
                    self.assertLessEqual(
                        max_x,
                        float(im.width - 72),
                        f"Header title collided with icons (w={im.width}, x={max_x:.1f}): {ln.text!r}",
                    )

        # 2. Verify game_3d_shapes arbitrary-angle rotation rotates shapes cleanly without reflecting corner text
        rng_g = random.Random(505)
        for _ in range(8):
            sample = render_sample(
                catalog, rng_g, orientation_bucket="arbitrary_angle", source_type="game_3d_shapes", forced_intensity="pristine"
            )
            self.assertTrue(sample.ground_truth.strip())
            self.assertGreater(len(sample.lines), 0)
            for ln in sample.lines:
                xs = [p[0] for p in ln.points]
                ys = [p[1] for p in ln.points]
                self.assertGreaterEqual(min(xs), -1.0)
                self.assertGreaterEqual(min(ys), -1.0)
                self.assertLessEqual(max(xs), float(sample.image.width + 1))
                self.assertLessEqual(max(ys), float(sample.image.height + 1))

        # Direct pixel-level isolation check: rotated text overlay must keep corner alpha == 0
        txt_rgba = Image.new("RGBA", (240, 160), (0, 0, 0, 0))
        ImageDraw.Draw(txt_rgba).rectangle([(6, 6), (90, 28)], fill=(255, 255, 255, 255))
        box = TrackedLine(text="EDGE", points=((6.0, 6.0), (90.0, 6.0), (90.0, 28.0), (6.0, 28.0)), kind="both")
        rot_txt, rot_lines = _rotate_img_and_lines(
            txt_rgba, [box], 32.0, fill_rgb=(0, 0, 0, 0), border_mode="constant"
        )
        self.assertEqual(len(rot_lines), 1)
        for cx, cy in ((2, 2), (rot_txt.width - 3, 2), (2, rot_txt.height - 3), (rot_txt.width - 3, rot_txt.height - 3)):
            self.assertEqual(rot_txt.getpixel((cx, cy))[3], 0)

    def test_archive_mode_streams_tar_and_omnipak1_without_loose_files(self) -> None:
        import subprocess
        import sys
        import tarfile
        from collections import Counter
        from kaggle.pack_rec_crops import verify_rec_pack

        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "arch_ds"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.synth.generate_dataset",
                    "--output-dir",
                    str(out_dir),
                    "--train-count",
                    "9",
                    "--val-count",
                    "9",
                    "--workers",
                    "1",
                    "--seed",
                    "777",
                    "--profile",
                    "v2_ui_clean",
                    "--stratify-sources",
                    "--archive-mode",
                    "--archive-chunk-size",
                    "4",
                ],
                cwd=str(repo_root),
                check=True,
            )
            self.assertFalse((out_dir / "images").exists())
            self.assertFalse((out_dir / "rec_images").exists())
            tar_path = out_dir / "images_and_crops.tar"
            pack_path = out_dir / "rec_pack.dat"
            self.assertTrue(tar_path.is_file())
            self.assertTrue(pack_path.is_file())

            det_train = [l.split("\t", 1)[0] for l in (out_dir / "det_train.txt").read_text(encoding="utf-8").splitlines() if "\t" in l]
            det_val = [l.split("\t", 1)[0] for l in (out_dir / "det_val.txt").read_text(encoding="utf-8").splitlines() if "\t" in l]
            self.assertEqual(len(det_train), 9)
            self.assertEqual(len(det_val), 9)
            with tarfile.open(tar_path, "r") as tf:
                names = set(tf.getnames())
                for rel in (*det_train, *det_val):
                    self.assertIn(rel, names)

            rec_train = [l for l in (out_dir / "rec_train.txt").read_text(encoding="utf-8").splitlines() if "\t" in l]
            rec_val = [l for l in (out_dir / "rec_val.txt").read_text(encoding="utf-8").splitlines() if "\t" in l]
            vinfo = verify_rec_pack(pack_path, expected_count=len(rec_train) + len(rec_val))
            self.assertEqual(vinfo["count"], len(rec_train) + len(rec_val))

            manifest_rows = [json.loads(l) for l in (out_dir / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            train_sources = Counter(r["source_type"] for r in manifest_rows if r["split"] == "train")
            self.assertEqual(len(train_sources), 9)
            self.assertTrue(all(cnt == 1 for cnt in train_sources.values()), f"Expected uniform 1/9 sources: {train_sources}")

    def test_uniform_profile_removes_modifier_and_intensity_restrictions(self) -> None:
        from collections import Counter
        import random
        from src.synth.degradations import MODIFIER_FUNCTIONS, MODIFIER_POOL_BY_SOURCE, sample_noise_spec
        from src.synth.generate_dataset import BUCKET_WEIGHTS_BY_PROFILE
        from src.synth.renderers import ORIENTATION_BUCKETS, SOURCE_TYPES, SOURCE_WEIGHTS_BY_PROFILE

        self.assertEqual(set(SOURCE_WEIGHTS_BY_PROFILE["uniform"].keys()), set(SOURCE_TYPES))
        self.assertEqual(set(BUCKET_WEIGHTS_BY_PROFILE["uniform"].keys()), set(ORIENTATION_BUCKETS))
        src_vals = list(SOURCE_WEIGHTS_BY_PROFILE["uniform"].values())
        self.assertTrue(all(abs(v - 1.0 / len(SOURCE_TYPES)) < 1e-9 for v in src_vals))

        rng = random.Random(2028)
        web_only_pool = set(MODIFIER_POOL_BY_SOURCE["web_ui_screenshot"])
        seen_mods = set()
        seen_intensities = Counter()
        saw_blur_overlap = False
        for _ in range(400):
            spec = sample_noise_spec("web_ui_screenshot", rng, profile="uniform")
            seen_intensities[spec.intensity] += 1
            seen_mods.update(spec.applied_modifiers)
            if "defocus_blur" in spec.applied_modifiers and "motion_blur" in spec.applied_modifiers:
                saw_blur_overlap = True

        self.assertEqual(set(seen_intensities.keys()), {"pristine", "light", "medium", "heavy_combo"})
        self.assertTrue(seen_mods - web_only_pool, "Expected unrestricted modifiers outside web_ui_screenshot pool")
        self.assertEqual(seen_mods, set(MODIFIER_FUNCTIONS.keys()))
        self.assertTrue(saw_blur_overlap, "Expected unrestricted co-occurrence of defocus_blur and motion_blur")


if __name__ == "__main__":
    unittest.main()
