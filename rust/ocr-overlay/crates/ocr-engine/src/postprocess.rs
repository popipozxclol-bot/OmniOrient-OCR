//! Pure Rust PP-OCRv5 preprocessing, DBPostProcess, perspective cropping, and CTC decoding.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedQuad {
    /// Ordered clockwise from top-left: [tl, tr, br, bl] in pixel coordinates of source frame.
    pub pts: [[f32; 2]; 4],
    pub score: f32,
}

/// Bilinear resize + BGR ImageNet normalization directly into NCHW [1, 3, nh, nw] f32 buffer.
/// Input `frame_bgra` must be tightly packed BGRA (4 bytes/pixel, stride = src_w * 4).
pub fn prepare_det_input_bgra(
    frame_bgra: &[u8],
    src_w: usize,
    src_h: usize,
    limit_side_len: usize,
) -> (Vec<f32>, usize, usize) {
    let max_side = src_w.max(src_h).max(1) as f32;
    let ratio = if max_side > limit_side_len as f32 {
        limit_side_len as f32 / max_side
    } else {
        1.0
    };
    let nw = (((src_w as f32 * ratio) / 32.0).round() as usize).max(1) * 32;
    let nh = (((src_h as f32 * ratio) / 32.0).round() as usize).max(1) * 32;

    let plane = nh * nw;
    let mut out = vec![0.0f32; 3 * plane];
    let mean = [0.485f32, 0.456f32, 0.406f32];
    let std = [0.229f32, 0.224f32, 0.225f32];
    let inv255 = 1.0f32 / 255.0;

    let sx_scale = src_w as f32 / nw as f32;
    let sy_scale = src_h as f32 / nh as f32;
    let max_sx = (src_w.saturating_sub(1)) as f32;
    let max_sy = (src_h.saturating_sub(1)) as f32;

    let (ch0, rest) = out.split_at_mut(plane);
    let (ch1, ch2) = rest.split_at_mut(plane);

    for dy in 0..nh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;

        let row0 = y0 * src_w * 4;
        let row1 = y1 * src_w * 4;
        let dst_row = dy * nw;

        for dx in 0..nw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let i00 = row0 + x0 * 4;
            let i10 = row0 + x1 * 4;
            let i01 = row1 + x0 * 4;
            let i11 = row1 + x1 * 4;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let b = (frame_bgra[i00] as f32 * w00
                + frame_bgra[i10] as f32 * w10
                + frame_bgra[i01] as f32 * w01
                + frame_bgra[i11] as f32 * w11)
                * inv255;
            let g = (frame_bgra[i00 + 1] as f32 * w00
                + frame_bgra[i10 + 1] as f32 * w10
                + frame_bgra[i01 + 1] as f32 * w01
                + frame_bgra[i11 + 1] as f32 * w11)
                * inv255;
            let r = (frame_bgra[i00 + 2] as f32 * w00
                + frame_bgra[i10 + 2] as f32 * w10
                + frame_bgra[i01 + 2] as f32 * w01
                + frame_bgra[i11 + 2] as f32 * w11)
                * inv255;

            let idx = dst_row + dx;
            ch0[idx] = (b - mean[0]) / std[0];
            ch1[idx] = (g - mean[1]) / std[1];
            ch2[idx] = (r - mean[2]) / std[2];
        }
    }

    (out, nw, nh)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pt(f32, f32);

fn cross(o: Pt, a: Pt, b: Pt) -> f32 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn convex_hull(mut pts: Vec<Pt>) -> Vec<Pt> {
    if pts.len() <= 2 {
        return pts;
    }
    pts.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap()
            .then_with(|| a.1.partial_cmp(&b.1).unwrap())
    });
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

struct MinRect {
    center: Pt,
    u: Pt,
    v: Pt,
    width: f32,
    height: f32,
}

impl MinRect {
    fn corners(&self) -> [Pt; 4] {
        let hw = self.width * 0.5;
        let hh = self.height * 0.5;
        let ux = self.u.0 * hw;
        let uy = self.u.1 * hw;
        let vx = self.v.0 * hh;
        let vy = self.v.1 * hh;
        [
            Pt(self.center.0 - ux - vx, self.center.1 - uy - vy),
            Pt(self.center.0 + ux - vx, self.center.1 + uy - vy),
            Pt(self.center.0 + ux + vx, self.center.1 + uy + vy),
            Pt(self.center.0 - ux + vx, self.center.1 - uy + vy),
        ]
    }
}

fn min_area_rect(hull: &[Pt]) -> Option<MinRect> {
    if hull.is_empty() {
        return None;
    }
    if hull.len() == 1 {
        return Some(MinRect {
            center: hull[0],
            u: Pt(1.0, 0.0),
            v: Pt(0.0, 1.0),
            width: 1.0,
            height: 1.0,
        });
    }
    if hull.len() == 2 {
        let dx = hull[1].0 - hull[0].0;
        let dy = hull[1].1 - hull[0].1;
        let len = (dx * dx + dy * dy).sqrt().max(1e-6);
        let u = Pt(dx / len, dy / len);
        let v = Pt(-u.1, u.0);
        return Some(MinRect {
            center: Pt((hull[0].0 + hull[1].0) * 0.5, (hull[0].1 + hull[1].1) * 0.5),
            u,
            v,
            width: len,
            height: 1.0,
        });
    }

    let mut best_area = f32::INFINITY;
    let mut best: Option<MinRect> = None;

    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let u = Pt(dx / len, dy / len);
        let v = Pt(-u.1, u.0);

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        for &p in hull {
            let pu = p.0 * u.0 + p.1 * u.1;
            let pv = p.0 * v.0 + p.1 * v.1;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }

        let w = (max_u - min_u).max(1.0);
        let h = (max_v - min_v).max(1.0);
        let area = w * h;
        if area < best_area {
            best_area = area;
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let center = Pt(cu * u.0 + cv * v.0, cu * u.1 + cv * v.1);
            best = Some(MinRect {
                center,
                u,
                v,
                width: w,
                height: h,
            });
        }
    }

    best
}

/// Orders 4 corners to match PaddleOCR `get_mini_boxes`: [top-left, top-right, bottom-right, bottom-left].
fn order_quad_points(mut pts: [Pt; 4]) -> [[f32; 2]; 4] {
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (tl, bl) = if pts[1].1 > pts[0].1 {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[3].1 > pts[2].1 {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };
    [[tl.0, tl.1], [tr.0, tr.1], [br.0, br.1], [bl.0, bl.1]]
}

fn box_score_fast(prob: &[f32], w: usize, h: usize, rect: &MinRect) -> f32 {
    let corners = rect.corners();
    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymin = f32::INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    for c in &corners {
        xmin = xmin.min(c.0);
        xmax = xmax.max(c.0);
        ymin = ymin.min(c.1);
        ymax = ymax.max(c.1);
    }
    let ix0 = (xmin.floor() as isize).clamp(0, (w as isize) - 1) as usize;
    let ix1 = (xmax.ceil() as isize).clamp(0, (w as isize) - 1) as usize;
    let iy0 = (ymin.floor() as isize).clamp(0, (h as isize) - 1) as usize;
    let iy1 = (ymax.ceil() as isize).clamp(0, (h as isize) - 1) as usize;

    let hw = rect.width * 0.5 + 0.5;
    let hh = rect.height * 0.5 + 0.5;
    let mut sum = 0.0f64;
    let mut count = 0u64;

    for y in iy0..=iy1 {
        let py = y as f32 - rect.center.1;
        let row = y * w;
        for x in ix0..=ix1 {
            let px = x as f32 - rect.center.0;
            let du = (px * rect.u.0 + py * rect.u.1).abs();
            let dv = (px * rect.v.0 + py * rect.v.1).abs();
            if du <= hw && dv <= hh {
                sum += prob[row + x] as f64;
                count += 1;
            }
        }
    }

    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

/// Pure-Rust DBPostProcess (`box_type="quad"`).
pub fn db_postprocess(
    prob: &[f32],
    map_w: usize,
    map_h: usize,
    dest_w: usize,
    dest_h: usize,
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
    max_candidates: usize,
    min_size: f32,
) -> Vec<DetectedQuad> {
    if map_w == 0 || map_h == 0 || prob.len() < map_w * map_h {
        return Vec::new();
    }

    let total = map_w * map_h;
    let mut visited = vec![0u8; total];
    let mut queue = VecDeque::with_capacity(256);
    let mut boundary_pts = Vec::with_capacity(256);
    let mut results = Vec::new();

    let scale_x = dest_w as f32 / map_w as f32;
    let scale_y = dest_h as f32 / map_h as f32;

    for start_idx in 0..total {
        if prob[start_idx] <= thresh || visited[start_idx] != 0 {
            continue;
        }
        if results.len() >= max_candidates {
            break;
        }

        visited[start_idx] = 1;
        queue.clear();
        boundary_pts.clear();
        queue.push_back(start_idx);

        let mut comp_count = 0usize;
        while let Some(idx) = queue.pop_front() {
            comp_count += 1;
            let x = idx % map_w;
            let y = idx / map_w;

            // A pixel is on the outer/inner boundary if any 4-neighbor is background or image edge.
            let is_border = x == 0
                || y == 0
                || x + 1 == map_w
                || y + 1 == map_h
                || prob[idx - 1] <= thresh
                || prob[idx + 1] <= thresh
                || prob[idx - map_w] <= thresh
                || prob[idx + map_w] <= thresh;
            if is_border {
                boundary_pts.push(Pt(x as f32, y as f32));
            }

            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(map_h - 1);
            let x_min = x.saturating_sub(1);
            let x_max = (x + 1).min(map_w - 1);

            for ny in y_min..=y_max {
                let nrow = ny * map_w;
                for nx in x_min..=x_max {
                    let nidx = nrow + nx;
                    if visited[nidx] == 0 && prob[nidx] > thresh {
                        visited[nidx] = 1;
                        queue.push_back(nidx);
                    }
                }
            }
        }

        if comp_count < 4 || boundary_pts.len() < 3 {
            continue;
        }

        let hull = convex_hull(std::mem::take(&mut boundary_pts));
        let Some(rect) = min_area_rect(&hull) else {
            continue;
        };
        if rect.width.min(rect.height) < min_size {
            continue;
        }

        let score = box_score_fast(prob, map_w, map_h, &rect);
        if score < box_thresh {
            continue;
        }

        // Exact analytical DB unclip expansion on rectangle: distance = area * ratio / perimeter.
        let perim = 2.0 * (rect.width + rect.height);
        let dist = if perim > 1e-6 {
            (rect.width * rect.height * unclip_ratio) / perim
        } else {
            0.0
        };
        let exp_rect = MinRect {
            center: rect.center,
            u: rect.u,
            v: rect.v,
            width: rect.width + 2.0 * dist,
            height: rect.height + 2.0 * dist,
        };
        if exp_rect.width.min(exp_rect.height) < min_size + 2.0 {
            continue;
        }

        let mut corners = exp_rect.corners();
        for c in &mut corners {
            c.0 = (c.0 * scale_x).round().clamp(0.0, dest_w as f32);
            c.1 = (c.1 * scale_y).round().clamp(0.0, dest_h as f32);
        }

        results.push(DetectedQuad {
            pts: order_quad_points(corners),
            score,
        });
    }

    results
}

/// Vertical quad padding matching `expand_quad_vertically` in `src/eval/infer_local.py`.
pub fn expand_quad_vertically(
    pts: [[f32; 2]; 4],
    img_w: usize,
    img_h: usize,
    pad_ratio: f32,
    min_pad_px: f32,
    max_pad_px: f32,
) -> [[f32; 2]; 4] {
    if pad_ratio <= 0.0 && min_pad_px <= 0.0 {
        return pts;
    }
    let vl = [pts[3][0] - pts[0][0], pts[3][1] - pts[0][1]];
    let vr = [pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]];
    let hl = (vl[0] * vl[0] + vl[1] * vl[1]).sqrt();
    let hr = (vr[0] * vr[0] + vr[1] * vr[1]).sqrt();
    if hl < 1e-3 || hr < 1e-3 {
        return pts;
    }
    let nl = [vl[0] / hl, vl[1] / hl];
    let nr = [vr[0] / hr, vr[1] / hr];
    let box_h = 0.5 * (hl + hr);
    let mut pad = min_pad_px.max(box_h * pad_ratio);
    if max_pad_px > 0.0 {
        pad = pad.min(max_pad_px);
    }

    let max_x = img_w.saturating_sub(1) as f32;
    let max_y = img_h.saturating_sub(1) as f32;
    [
        [
            (pts[0][0] - nl[0] * pad).clamp(0.0, max_x),
            (pts[0][1] - nl[1] * pad).clamp(0.0, max_y),
        ],
        [
            (pts[1][0] - nr[0] * pad).clamp(0.0, max_x),
            (pts[1][1] - nr[1] * pad).clamp(0.0, max_y),
        ],
        [
            (pts[2][0] + nr[0] * pad).clamp(0.0, max_x),
            (pts[2][1] + nr[1] * pad).clamp(0.0, max_y),
        ],
        [
            (pts[3][0] + nl[0] * pad).clamp(0.0, max_x),
            (pts[3][1] + nl[1] * pad).clamp(0.0, max_y),
        ],
    ]
}

/// Solves projective homography mapping unit square [0,1]^2 -> quad `pts`,
/// equivalent to `cv2.getPerspectiveTransform` inverted for sampling.
fn homography_unit_to_quad(pts: [[f32; 2]; 4]) -> [f64; 9] {
    let x0 = pts[0][0] as f64;
    let y0 = pts[0][1] as f64;
    let x1 = pts[1][0] as f64;
    let y1 = pts[1][1] as f64;
    let x2 = pts[2][0] as f64;
    let y2 = pts[2][1] as f64;
    let x3 = pts[3][0] as f64;
    let y3 = pts[3][1] as f64;

    let dx1 = x1 - x2;
    let dx2 = x3 - x2;
    let dx3 = x0 - x1 + x2 - x3;
    let dy1 = y1 - y2;
    let dy2 = y3 - y2;
    let dy3 = y0 - y1 + y2 - y3;

    let denom = dx1 * dy2 - dx2 * dy1;
    let (g, h) = if denom.abs() < 1e-12 {
        (0.0, 0.0)
    } else {
        (
            (dx3 * dy2 - dx2 * dy3) / denom,
            (dx1 * dy3 - dx3 * dy1) / denom,
        )
    };
    let a = x1 - x0 + g * x1;
    let b = x3 - x0 + h * x3;
    let c = x0;
    let d = y1 - y0 + g * y1;
    let e = y3 - y0 + h * y3;
    let f = y0;
    [a, b, c, d, e, f, g, h, 1.0]
}

/// Extracts perspective-rectified BGR crop (matching `get_rotate_crop_image`) and formats [1, 3, 48, rec_w] f32 input.
pub fn prepare_rec_input_from_bgra(
    frame_bgra: &[u8],
    src_w: usize,
    src_h: usize,
    quad: [[f32; 2]; 4],
    fixed_img_w: usize,
) -> (Vec<f32>, usize) {
    let dist = |a: [f32; 2], b: [f32; 2]| -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        (dx * dx + dy * dy).sqrt()
    };
    let crop_w = dist(quad[0], quad[1]).max(dist(quad[2], quad[3])).round().max(1.0) as usize;
    let crop_h = dist(quad[0], quad[3]).max(dist(quad[1], quad[2])).round().max(1.0) as usize;

    let hom = homography_unit_to_quad(quad);
    let mut crop_bgr = vec![0u8; crop_w * crop_h * 3];
    let max_x = src_w.saturating_sub(1) as isize;
    let max_y = src_h.saturating_sub(1) as isize;

    for cy in 0..crop_h {
        let v = cy as f64 / crop_h.max(1) as f64;
        for cx in 0..crop_w {
            let u = cx as f64 / crop_w.max(1) as f64;
            let w_proj = hom[6] * u + hom[7] * v + hom[8];
            let sx = ((hom[0] * u + hom[1] * v + hom[2]) / w_proj) as f32;
            let sy = ((hom[3] * u + hom[4] * v + hom[5]) / w_proj) as f32;

            // Bilinear with BORDER_REPLICATE clamping
            let x0 = (sx.floor() as isize).clamp(0, max_x) as usize;
            let x1 = ((sx.floor() as isize) + 1).clamp(0, max_x) as usize;
            let y0 = (sy.floor() as isize).clamp(0, max_y) as usize;
            let y1 = ((sy.floor() as isize) + 1).clamp(0, max_y) as usize;
            let wx = (sx - sx.floor()).clamp(0.0, 1.0);
            let wy = (sy - sy.floor()).clamp(0.0, 1.0);
            let wx0 = 1.0 - wx;
            let wy0 = 1.0 - wy;

            let i00 = (y0 * src_w + x0) * 4;
            let i10 = (y0 * src_w + x1) * 4;
            let i01 = (y1 * src_w + x0) * 4;
            let i11 = (y1 * src_w + x1) * 4;

            let out_i = (cy * crop_w + cx) * 3;
            for c in 0..3 {
                let val = frame_bgra[i00 + c] as f32 * (wx0 * wy0)
                    + frame_bgra[i10 + c] as f32 * (wx * wy0)
                    + frame_bgra[i01 + c] as f32 * (wx0 * wy)
                    + frame_bgra[i11 + c] as f32 * (wx * wy);
                crop_bgr[out_i + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    // Rotate 90 degrees CCW if vertical (`h / w >= 1.5`), matching `np.rot90`.
    let (eff_bgr, eff_w, eff_h) = if (crop_h as f32) / (crop_w as f32) >= 1.5 {
        let mut rot = vec![0u8; crop_w * crop_h * 3];
        let new_w = crop_h;
        let new_h = crop_w;
        for y in 0..crop_h {
            for x in 0..crop_w {
                let ny = crop_w - 1 - x;
                let nx = y;
                let s = (y * crop_w + x) * 3;
                let d = (ny * new_w + nx) * 3;
                rot[d..d + 3].copy_from_slice(&crop_bgr[s..s + 3]);
            }
        }
        (rot, new_w, new_h)
    } else {
        (crop_bgr, crop_w, crop_h)
    };

    let img_h = 48usize;
    let ratio = eff_w as f32 / eff_h.max(1) as f32;
    let resized_w = ((img_h as f32 * ratio).ceil() as usize).clamp(1, fixed_img_w);
    let rec_w = fixed_img_w.max(resized_w);

    let plane = img_h * rec_w;
    let mut tensor = vec![0.0f32; 3 * plane];
    let (ch0, rest) = tensor.split_at_mut(plane);
    let (ch1, ch2) = rest.split_at_mut(plane);

    let sx_scale = eff_w as f32 / resized_w as f32;
    let sy_scale = eff_h as f32 / img_h as f32;
    let max_ex = eff_w.saturating_sub(1) as f32;
    let max_ey = eff_h.saturating_sub(1) as f32;

    for dy in 0..img_h {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_ey);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(eff_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;

        for dx in 0..resized_w {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_ex);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(eff_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let i00 = (y0 * eff_w + x0) * 3;
            let i10 = (y0 * eff_w + x1) * 3;
            let i01 = (y1 * eff_w + x0) * 3;
            let i11 = (y1 * eff_w + x1) * 3;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let b = eff_bgr[i00] as f32 * w00
                + eff_bgr[i10] as f32 * w10
                + eff_bgr[i01] as f32 * w01
                + eff_bgr[i11] as f32 * w11;
            let g = eff_bgr[i00 + 1] as f32 * w00
                + eff_bgr[i10 + 1] as f32 * w10
                + eff_bgr[i01 + 1] as f32 * w01
                + eff_bgr[i11 + 1] as f32 * w11;
            let r = eff_bgr[i00 + 2] as f32 * w00
                + eff_bgr[i10 + 2] as f32 * w10
                + eff_bgr[i01 + 2] as f32 * w01
                + eff_bgr[i11 + 2] as f32 * w11;

            let idx = dy * rec_w + dx;
            ch0[idx] = (b / 255.0 - 0.5) / 0.5;
            ch1[idx] = (g / 255.0 - 0.5) / 0.5;
            ch2[idx] = (r / 255.0 - 0.5) / 0.5;
        }
    }

    (tensor, rec_w)
}

pub fn load_ctc_dict(raw_txt: &str, use_space_char: bool) -> Vec<String> {
    let mut chars = Vec::with_capacity(520);
    chars.push(String::new()); // index 0 = CTC blank
    for line in raw_txt.lines() {
        let token = line.trim_end_matches('\r');
        chars.push(token.to_string());
    }
    if use_space_char {
        chars.push(" ".to_string());
    }
    chars
}

/// Decodes [T, C] CTC output logits/probabilities identically to `CTCLabelDecode`.
pub fn ctc_greedy_decode(logits: &[f32], steps: usize, classes: usize, dict: &[String]) -> (String, f32) {
    let mut text = String::new();
    let mut prev_id = usize::MAX;
    let mut conf_sum = 0.0f64;
    let mut conf_n = 0usize;

    for t in 0..steps {
        let row = &logits[t * classes..(t + 1) * classes];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = c;
            }
        }
        let is_dup = best_id == prev_id;
        prev_id = best_id;
        if best_id == 0 || is_dup {
            continue;
        }
        if let Some(ch) = dict.get(best_id) {
            text.push_str(ch);
            conf_sum += best_val as f64;
            conf_n += 1;
        }
    }

    let avg_conf = if conf_n == 0 {
        0.0
    } else {
        (conf_sum / conf_n as f64) as f32
    };
    (text, avg_conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_postprocess_finds_horizontal_and_tilted_boxes() {
        let w = 128usize;
        let h = 64usize;
        let mut prob = vec![0.0f32; w * h];
        // Horizontal band
        for y in 12..22 {
            for x in 15..75 {
                prob[y * w + x] = 0.9;
            }
        }
        let boxes = db_postprocess(&prob, w, h, 1280, 640, 0.3, 0.6, 1.5, 1000, 3.0);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].score > 0.85);
        assert!(boxes[0].pts[1][0] > boxes[0].pts[0][0]);
        assert!(boxes[0].pts[2][1] > boxes[0].pts[1][1]);
    }

    #[test]
    fn ctc_decode_collapses_repeats_and_blanks() {
        let dict = load_ctc_dict("a\nb\nc\n", true);
        // classes = 5 (0=blank, 1='a', 2='b', 3='c', 4=' ')
        let mut logits = vec![0.0f32; 6 * 5];
        let seq = [1, 1, 0, 2, 4, 3];
        for (t, &c) in seq.iter().enumerate() {
            logits[t * 5 + c] = 0.95;
        }
        let (text, conf) = ctc_greedy_decode(&logits, 6, 5, &dict);
        assert_eq!(text, "ab c");
        assert!((conf - 0.95).abs() < 1e-4);
    }
}
