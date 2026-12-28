//! Pure-Rust PP-OCRv5 ONNX Runtime inference engine (`det` + single-crop `rec`).

pub mod postprocess;

use std::path::Path;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

use postprocess::{
    ctc_greedy_decode, db_postprocess, expand_quad_vertically, load_ctc_dict,
    prepare_det_input_bgra, prepare_rec_input_from_bgra, DetectedQuad,
};

#[derive(Clone, Debug)]
pub struct DetConfig {
    pub limit_side_len: usize,
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
    pub max_candidates: usize,
    pub min_size: f32,
}

impl Default for DetConfig {
    fn default() -> Self {
        Self {
            limit_side_len: 960,
            thresh: 0.25,
            box_thresh: 0.45,
            unclip_ratio: 1.75,
            max_candidates: 1000,
            min_size: 3.0,
        }
    }
}

pub struct OcrEngine {
    _env: Environment,
    det_session: Session,
    det_input_name: String,
    rec_session: Session,
    rec_input_name: String,
    dict: Vec<String>,
    pub det_cfg: DetConfig,
    pub crop_pad_ratio: f32,
    pub fixed_rec_w: usize,
}

impl OcrEngine {
    pub fn load(
        onnxruntime_dll: &Path,
        det_onnx: &Path,
        rec_onnx: &Path,
        dict_path: &Path,
        cpu_threads: usize,
        det_cfg: DetConfig,
    ) -> Result<Self, String> {
        let env = ort::init_from(onnxruntime_dll)
            .map_err(|e| format!("Failed to load {}: {e}", onnxruntime_dll.display()))?
            .with_name("omni_ocr_overlay")
            .build()
            .map_err(|e| format!("ort::Environment build failed: {e}"))?;

        let threads = cpu_threads.max(1);
        let det_session = Session::builder(&env)
            .map_err(|e| format!("Det SessionBuilder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("Det opt level failed: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("Det intra threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("Det inter threads failed: {e}"))?
            .commit_from_file(det_onnx)
            .map_err(|e| format!("Failed to load det model {}: {e}", det_onnx.display()))?;

        let rec_session = Session::builder(&env)
            .map_err(|e| format!("Rec SessionBuilder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("Rec opt level failed: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("Rec intra threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("Rec inter threads failed: {e}"))?
            .commit_from_file(rec_onnx)
            .map_err(|e| format!("Failed to load rec model {}: {e}", rec_onnx.display()))?;

        let det_input_name = det_session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());
        let rec_input_name = rec_session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let dict_raw = std::fs::read_to_string(dict_path)
            .map_err(|e| format!("Failed to read dict {}: {e}", dict_path.display()))?;
        let dict = load_ctc_dict(&dict_raw, true);

        Ok(Self {
            _env: env,
            det_session,
            det_input_name,
            rec_session,
            rec_input_name,
            dict,
            det_cfg,
            crop_pad_ratio: 0.20,
            fixed_rec_w: 320,
        })
    }

    pub fn detect_bgra(
        &mut self,
        frame_bgra: &[u8],
        src_w: usize,
        src_h: usize,
    ) -> Result<Vec<DetectedQuad>, String> {
        let (buf, nw, nh) =
            prepare_det_input_bgra(frame_bgra, src_w, src_h, self.det_cfg.limit_side_len);
        let tensor = TensorRef::from_array_view(([1usize, 3, nh, nw], buf.as_slice()))
            .map_err(|e| format!("det TensorRef failed: {e}"))?;
        let outputs = self
            .det_session
            .run(ort::inputs![self.det_input_name.as_str() => tensor])
            .map_err(|e| format!("det run failed: {e}"))?;

        let (shape, prob) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("det extract failed: {e}"))?;
        let dims: &[i64] = &*shape;
        let (map_h, map_w) = if dims.len() == 4 {
            (dims[2] as usize, dims[3] as usize)
        } else if dims.len() == 2 {
            (dims[0] as usize, dims[1] as usize)
        } else {
            (nh, nw)
        };

        Ok(db_postprocess(
            prob,
            map_w,
            map_h,
            src_w,
            src_h,
            self.det_cfg.thresh,
            self.det_cfg.box_thresh,
            self.det_cfg.unclip_ratio,
            self.det_cfg.max_candidates,
            self.det_cfg.min_size,
        ))
    }

    pub fn recognize_quad_bgra(
        &mut self,
        frame_bgra: &[u8],
        src_w: usize,
        src_h: usize,
        pts: [[f32; 2]; 4],
    ) -> Result<(String, f32), String> {
        let padded = expand_quad_vertically(pts, src_w, src_h, self.crop_pad_ratio, 2.5, 4.5);
        let (buf, rec_w) =
            prepare_rec_input_from_bgra(frame_bgra, src_w, src_h, padded, self.fixed_rec_w);
        let tensor = TensorRef::from_array_view(([1usize, 3, 48, rec_w], buf.as_slice()))
            .map_err(|e| format!("rec TensorRef failed: {e}"))?;
        let outputs = self
            .rec_session
            .run(ort::inputs![self.rec_input_name.as_str() => tensor])
            .map_err(|e| format!("rec run failed: {e}"))?;

        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("rec extract failed: {e}"))?;
        let dims: &[i64] = &*shape;
        if dims.len() != 3 {
            return Err(format!("Unexpected rec output shape: {dims:?}"));
        }
        let steps = dims[1] as usize;
        let classes = dims[2] as usize;
        Ok(ctc_greedy_decode(logits, steps, classes, &self.dict))
    }
}
