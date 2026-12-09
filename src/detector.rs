// ONNX inference worker: loads the selected model, preprocesses captured frames
// and decodes the YOLO / SunPoint raw outputs into detections.
use crate::shared::{Detection, Latest, ModelInfo, ModelStatus, RawFrame, Shared};
use ort::session::Session;
use ort::value::Tensor;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct LoadedModel {
    session: Session,
    input_name: String,
    input_shape: Vec<i64>,
    output_names: Vec<String>,
    output_shapes: Vec<(String, Vec<i64>)>,
    device: String,
}

pub fn spawn(shared: Arc<Shared>, latest: Arc<Latest<RawFrame>>) {
    std::thread::spawn(move || run(shared, latest));
}

fn run(shared: Arc<Shared>, latest: Arc<Latest<RawFrame>>) {
    let env = match ort::init().with_name("stalzone_vision_assist").build() {
        Ok(env) => env,
        Err(err) => {
            *shared.model.lock().unwrap() = ModelStatus::Error(format!("ONNX Runtime init failed: {err}"));
            return;
        }
    };

    let mut model: Option<LoadedModel> = None;
    let mut loaded_path = String::new();
    let mut loaded_generation = 0u64;
    let mut last_error = String::new();
    // Previous frame's boxes plus a per-class "how often this class flashes
    // for a single frame" estimate. This is what adapts while playing.
    let mut history: Vec<Detection> = Vec::new();
    let mut class_noise: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
    let mut last_collect = Instant::now() - Duration::from_secs(10);
    let mut measure = RecoilMeasure::default();

    while !shared.is_exiting() {
        let settings = shared.settings_snapshot();
        let generation = shared.model_reload.load(std::sync::atomic::Ordering::Relaxed);

        if settings.model_path != loaded_path || generation != loaded_generation {
            loaded_path = settings.model_path.clone();
            loaded_generation = generation;
            model = None;
            // Class indices of another model mean something else.
            history.clear();
            class_noise.clear();
            if loaded_path.trim().is_empty() {
                *shared.model.lock().unwrap() = ModelStatus::Empty;
            } else {
                *shared.model.lock().unwrap() = ModelStatus::Loading(loaded_path.clone());
                match load_model(&env, &loaded_path, settings.use_gpu) {
                    Ok(m) => {
                        let info = ModelInfo {
                            path: loaded_path.clone(),
                            input: m.input_shape.iter().map(|&d| if d < 0 { 0 } else { d as usize }).collect(),
                            outputs: m
                                .output_shapes
                                .iter()
                                .map(|(name, shape)| {
                                    (name.clone(), shape.iter().map(|&d| if d < 0 { 0 } else { d as usize }).collect())
                                })
                                .collect(),
                            device: m.device.clone(),
                        };
                        *shared.model.lock().unwrap() = ModelStatus::Loaded(info);
                        last_error.clear();
                        model = Some(m);
                    }
                    Err(err) => {
                        *shared.model.lock().unwrap() = ModelStatus::Error(err.clone());
                        last_error = err;
                    }
                }
            }
        }

        let Some(m) = model.as_mut() else {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };

        let Some(frame) = latest.wait(Duration::from_millis(100)) else {
            continue;
        };
        if !shared.running.load(std::sync::atomic::Ordering::Relaxed)
            || shared.paused.load(std::sync::atomic::Ordering::Relaxed)
        {
            continue;
        }

        let (in_w, in_h) = model_input_hw(&m.input_shape, settings.detection_size);
        let mut data = vec![0.0f32; 3 * in_w * in_h];
        let map = rgba_to_chw_f32(
            &frame.rgba,
            frame.width,
            frame.height,
            in_w,
            in_h,
            settings.letterbox,
            &mut data,
        );

        let started = Instant::now();
        match infer(m, data, map, in_w, in_h, &settings, frame.width, frame.height) {
            Ok(detections) => {
                let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                let mut detections = detections;
                let before = detections.items.clone();
                if settings.temporal_enabled {
                    temporal_filter(&mut detections.items, &settings, &history, &mut class_noise);
                }
                // Data collection for retraining. F4 always saves, automatic
                // mode only saves borderline frames: uncertain boxes or boxes
                // the temporal filter just dropped.
                let manual = shared
                    .collect_snapshot
                    .swap(false, std::sync::atomic::Ordering::Relaxed);
                // F5: the whole frame is a negative example, whatever the
                // model thought it saw. Used for mannequins and props.
                let negative = shared
                    .collect_negative
                    .swap(false, std::sync::atomic::Ordering::Relaxed);
                let uncertain = before
                    .iter()
                    .any(|d| d.confidence < settings.confidence + 0.25);
                let dropped = before.len() != detections.items.len();
                let interesting = !before.is_empty() && (uncertain || dropped);
                if manual
                    || negative
                    || (settings.collect_enabled
                        && interesting
                        && last_collect.elapsed() > Duration::from_millis(700))
                {
                    last_collect = Instant::now();
                    let dir = settings.collect_dir.clone();
                    let rgba = frame.rgba.clone();
                    let (w, h) = (frame.width, frame.height);
                    let items = if negative { Vec::new() } else { before.clone() };
                    std::thread::spawn(move || {
                        if let Err(err) = save_sample(&dir, &rgba, w, h, &items) {
                            eprintln!("[collect] {err}");
                        }
                    });
                }
                history = before;
                let count = detections.items.len();
                *shared.detections.lock().unwrap() = Some(detections);
                shared.set_stats(|s| {
                    s.infer_ms = elapsed_ms;
                    s.infer_fps = if elapsed_ms > 0.0 { 1000.0 / elapsed_ms } else { 0.0 };
                    s.detections = count;
                    s.latency_ms = frame.captured.elapsed().as_secs_f32() * 1000.0;
                });
            }
            Err(err) => {
                if err != last_error {
                    eprintln!("[detector] {err}");
                    last_error = err;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }

        if shared
            .measure_recoil
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            measure_recoil_frame(&shared, &settings, &frame, &mut measure);
        } else {
            measure = RecoilMeasure::default();
        }
    }
}

/// Downsampling factor of the grey patch: one patch row is this many screen pixels.
const PATCH_STEP: usize = 4;

/// One low-resolution grey patch of the scene, used to estimate how far the
/// picture moved between two frames.
struct GrayPatch {
    data: Vec<u8>,
    w: usize,
    h: usize,
    captured: Instant,
}

#[derive(Default)]
struct RecoilMeasure {
    prev: Option<GrayPatch>,
    total_px: f64,
    total_s: f64,
    started: Option<Instant>,
}

/// While the user fires at a wall without moving the mouse, the view kicks up
/// and the scene slides down on screen. Summing that shift over time gives
/// the recoil speed in px/s, which the interface converts to counts with the
/// calibrated sensitivity.
fn measure_recoil_frame(
    shared: &Shared,
    settings: &crate::shared::Settings,
    frame: &RawFrame,
    m: &mut RecoilMeasure,
) {
    // Only while the shot is actually held: switching to the game, walking
    // or standing still must not eat the measurement window.
    if !shared
        .firing
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        m.prev = None;
        return;
    }
    let started = *m.started.get_or_insert_with(Instant::now);
    if started.elapsed() > Duration::from_secs(12) {
        shared.measure_recoil.store(false, std::sync::atomic::Ordering::Relaxed);
        *m = RecoilMeasure::default();
        return;
    }
    let center = {
        let stats = shared.stats.lock().unwrap();
        crate::aim::aim_center(settings, frame.width, frame.height, stats.frame_origin)
    };
    let Some(current) = gray_patch(
        &frame.rgba,
        frame.width,
        frame.height,
        center.0 as i32,
        center.1 as i32,
        frame.captured,
    ) else {
        return;
    };
    if let Some(prev) = m.prev.take() {
        let dt = current.captured.duration_since(prev.captured).as_secs_f64();
        // Ignore stale or skipped frames: they are not one recoil step.
        if (0.005..0.2).contains(&dt) {
            if let Some(dy) = estimate_dy(&prev, &current) {
                // dy is in patch rows; one row is PATCH_STEP screen pixels.
                m.total_px += dy as f64 * PATCH_STEP as f64;
                m.total_s += dt;
            }
        }
    }
    m.prev = Some(current);
    if m.total_s >= 2.0 {
        let px_per_s = (m.total_px / m.total_s) as f32;
        shared.set_stats(|s| s.recoil_measured_px = Some(px_per_s));
        shared.measure_recoil.store(false, std::sync::atomic::Ordering::Relaxed);
        *m = RecoilMeasure::default();
    }
}

fn gray_patch(
    rgba: &[u8],
    w: u32,
    h: u32,
    cx: i32,
    cy: i32,
    captured: Instant,
) -> Option<GrayPatch> {
    // Above the crosshair: wall texture, away from muzzle flash and the weapon.
    let x0 = (cx - 150).max(0) as usize;
    let x1 = ((cx + 150).max(0) as u32).min(w) as usize;
    let y0 = (cy - 300).max(0) as usize;
    let y1 = ((cy - 80).max(0) as u32).min(h) as usize;
    if x1 <= x0 + 16 || y1 <= y0 + 16 {
        return None;
    }
    let step = PATCH_STEP;
    let pw = (x1 - x0) / step;
    let ph = (y1 - y0) / step;
    let mut data = Vec::with_capacity(pw * ph);
    let stride = w as usize;
    for row in 0..ph {
        let y = y0 + row * step;
        for col in 0..pw {
            let x = x0 + col * step;
            let i = (y * stride + x) * 4;
            let gray = (rgba[i] as u32 * 77 + rgba[i + 1] as u32 * 150 + rgba[i + 2] as u32 * 29)
                >> 8;
            data.push(gray as u8);
        }
    }
    Some(GrayPatch {
        data,
        w: pw,
        h: ph,
        captured,
    })
}

/// Vertical shift of the scene between two patches: positive means the
/// content moved down, i.e. the camera kicked up. `None` when the frames do
/// not match (muzzle flash, cut, big motion) or the shift is at the limit.
fn estimate_dy(prev: &GrayPatch, cur: &GrayPatch) -> Option<i32> {
    const MAX_SHIFT: i32 = 40;
    if prev.w != cur.w || prev.h != cur.h {
        return None;
    }
    let cost = |dy: i32| -> Option<f64> {
        let y0 = (-dy).max(0) as usize;
        let y1 = ((prev.h as i32 - dy).max(0) as usize).min(prev.h);
        if y1 <= y0 + 4 {
            return None;
        }
        let mut sum = 0u64;
        let mut n = 0u64;
        let mut y = y0;
        while y < y1 {
            let cy = (y as i32 + dy) as usize;
            let row_prev = &prev.data[y * prev.w..(y + 1) * prev.w];
            let row_cur = &cur.data[cy * cur.w..(cy + 1) * cur.w];
            let mut x = 0;
            while x < prev.w {
                sum += (row_prev[x] as i32 - row_cur[x] as i32).unsigned_abs() as u64;
                n += 1;
                x += 2;
            }
            y += 2;
        }
        if n == 0 {
            None
        } else {
            Some(sum as f64 / n as f64)
        }
    };

    let mut best: Option<(f64, i32)> = None;
    let mut dy = -MAX_SHIFT;
    while dy <= MAX_SHIFT {
        if let Some(c) = cost(dy) {
            if best.map_or(true, |(bc, _)| c < bc) {
                best = Some((c, dy));
            }
        }
        dy += 2;
    }
    let (mut best_cost, mut best_dy) = best?;
    // Refine around the coarse winner, keeping the best of both neighbours.
    for candidate in [best_dy - 1, best_dy + 1] {
        if let Some(c) = cost(candidate) {
            if c < best_cost {
                best_cost = c;
                best_dy = candidate;
            }
        }
    }
    if best_cost > 40.0 || best_dy.abs() >= MAX_SHIFT {
        return None;
    }
    Some(best_dy)
}

fn create_session(
    env: &ort::environment::Environment,
    path: &str,
    gpu: bool,
) -> Result<Session, String> {
    let mut builder = Session::builder(env).map_err(|e| format!("ONNX session builder: {e}"))?;
    if gpu {
        builder = builder
            .with_execution_providers([ort::ep::DirectML::default().build()])
            .map_err(|e| format!("DirectML: {e}"))?;
    }
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Не удалось загрузить модель: {e}"))
}

fn load_model(
    env: &ort::environment::Environment,
    path: &str,
    use_gpu: bool,
) -> Result<LoadedModel, String> {
    // GPU is preferred, but a broken driver or a missing DLL must not leave
    // the program without a model: fall back to CPU and say so.
    let (session, device) = if use_gpu {
        match create_session(env, path, true) {
            Ok(session) => (session, "GPU (DirectML)".to_string()),
            Err(err) => {
                eprintln!("[detector] {err}; откат на CPU");
                (
                    create_session(env, path, false)?,
                    "CPU (DirectML недоступен)".to_string(),
                )
            }
        }
    } else {
        (create_session(env, path, false)?, "CPU".to_string())
    };

    let input_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .ok_or_else(|| "У модели нет входов".to_string())?;

    let input_shape = match session.inputs()[0].dtype() {
        ort::value::ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
        _ => return Err("Вход модели не является тензором".to_string()),
    };

    let mut output_names = Vec::new();
    let mut output_shapes = Vec::new();
    for outlet in session.outputs() {
        let name = outlet.name().to_string();
        let shape = match outlet.dtype() {
            ort::value::ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
            _ => Vec::new(),
        };
        output_shapes.push((name.clone(), shape));
        output_names.push(name);
    }

    Ok(LoadedModel {
        session,
        input_name,
        input_shape,
        output_names,
        output_shapes,
        device,
    })
}

fn model_input_hw(shape: &[i64], fallback: u32) -> (usize, usize) {
    // NCHW: [batch, channels, height, width]
    let h = shape.get(2).copied().unwrap_or(-1);
    let w = shape.get(3).copied().unwrap_or(-1);
    let h = if h > 0 { h as usize } else { fallback as usize };
    let w = if w > 0 { w as usize } else { fallback as usize };
    (w, h)
}

fn infer(
    m: &mut LoadedModel,
    data: Vec<f32>,
    map: InputMap,
    in_w: usize,
    in_h: usize,
    settings: &crate::shared::Settings,
    frame_w: u32,
    frame_h: u32,
) -> Result<crate::shared::DetectionSet, String> {
    let tensor = Tensor::from_array(([1usize, 3, in_h, in_w], data))
        .map_err(|e| format!("Входной тензор: {e}"))?;

    let outputs = m
        .session
        .run(ort::inputs![m.input_name.as_str() => tensor])
        .map_err(|e| format!("Инференс: {e}"))?;

    let sunpoint = m.output_names.iter().any(|n| n == "heat")
        && m.output_names.iter().any(|n| n == "box")
        && m.output_names.iter().any(|n| n == "offset");

    let mut detections = if sunpoint {
        decode_sunpoint(&outputs, in_w as f32, in_h as f32, settings)?
    } else {
        if outputs.iter().next().is_none() {
            return Err("У модели нет выходов".to_string());
        }
        let output = &outputs[0];
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Выход модели не f32-тензор: {e}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        decode_yolo(
            data,
            &dims,
            settings.class_count,
            settings.yolo_objectness,
            settings.confidence,
            settings.nms,
            settings.max_detections,
        )
    };

    // Model input space -> captured frame space.
    for d in &mut detections {
        d.x = (d.x - map.ox) * map.sx;
        d.y = (d.y - map.oy) * map.sy;
        d.w *= map.sx;
        d.h *= map.sy;
    }

    // Filter here, once, so both the debug overlay and the aim loop see the
    // same cleaned-up list instead of re-filtering it differently.
    filter_detections(&mut detections, settings, frame_w, frame_h);

    Ok(crate::shared::DetectionSet {
        items: detections,
        published: Instant::now(),
    })
}

/// Keep only boxes that can plausibly be the player: one of the selected
/// classes, tall enough on screen and with a human-like width/height ratio.
fn filter_detections(detections: &mut Vec<Detection>, settings: &crate::shared::Settings, frame_w: u32, frame_h: u32) {
    let frame_h = frame_h.max(1) as f32;
    let frame_w = frame_w.max(1) as f32;
    let min_h = (frame_h * settings.min_box_height_percent / 100.0).max(4.0);
    let max_h = frame_h * settings.max_box_height_percent / 100.0;
    let min_aspect = settings.min_box_aspect.min(settings.max_box_aspect);
    let max_aspect = settings.max_box_aspect.max(settings.min_box_aspect);

    detections.retain(|d| {
        if d.class != settings.head_class && d.class != settings.body_class {
            return false;
        }
        // A head is much smaller than a body, especially at range.
        let is_head = d.class == settings.head_class && d.class != settings.body_class;
        let min_h = if is_head { min_h * 0.4 } else { min_h };
        if d.h < min_h || (max_h > min_h && d.h > max_h) {
            return false;
        }
        let aspect = d.w / d.h.max(1.0);
        if aspect < min_aspect || aspect > max_aspect {
            return false;
        }
        // A box hanging far outside the screen is never a valid target.
        if d.x + d.w < 0.0 || d.y + d.h < 0.0 || d.x > frame_w || d.y > frame_h {
            return false;
        }
        true
    });
}

/// Temporal consistency plus a small online adaptation.
///
/// A real player stays in roughly the same place for several frames; a false
/// positive usually flashes once. Such flashes are either dropped or required
/// to be much more confident. The per-class `noise` estimate grows when a
/// class keeps producing one-frame flashes, so its threshold rises on its own
/// while the program is used - no weight updates, no retraining.
fn temporal_filter(
    detections: &mut Vec<Detection>,
    settings: &crate::shared::Settings,
    history: &[Detection],
    noise: &mut std::collections::HashMap<usize, f32>,
) {
    const MATCH_DIST: f32 = 80.0;
    let mut keep = Vec::with_capacity(detections.len());
    for d in detections.iter() {
        let (cx, cy) = d.center();
        let persistent = history.iter().any(|p| {
            if p.class != d.class {
                return false;
            }
            let (px, py) = p.center();
            (px - cx).hypot(py - cy) < MATCH_DIST
        });
        let entry = noise.entry(d.class).or_insert(0.0);
        *entry += 0.05 * ((if persistent { 0.0 } else { 1.0 }) - *entry);
        let level = (*entry).clamp(0.0, 1.0);
        // The preferred class (usually the head) is small and flickers by
        // nature: making it harder to acquire than the body means aim always
        // falls back to the body box.
        let priority = settings.prefer_head && d.class == settings.head_class;
        // The adaptation only nudges the threshold: a real class that
        // flickers must never be locked out permanently.
        let threshold = if persistent {
            settings.confidence + 0.05 * level
        } else if priority {
            settings.confidence
        } else {
            settings.confidence + settings.temporal_new_conf_boost + 0.05 * level
        };
        if d.confidence > threshold {
            keep.push(*d);
        }
    }
    // A class that is absent decays back to zero: the estimate describes the
    // current scene, not everything ever seen.
    for (class, level) in noise.iter_mut() {
        if !detections.iter().any(|d| d.class == *class) {
            *level *= 0.8;
        }
    }
    *detections = keep;
}

/// Write one PNG plus a YOLO label file. An empty label file is a valid
/// negative example, which is exactly what helps against false positives.
fn save_sample(dir: &str, rgba: &[u8], w: u32, h: u32, items: &[Detection]) -> Result<(), String> {
    let root = std::path::Path::new(dir);
    let images = root.join("images");
    let labels = root.join("labels");
    std::fs::create_dir_all(&images).map_err(|e| format!("mkdir images: {e}"))?;
    std::fs::create_dir_all(&labels).map_err(|e| format!("mkdir labels: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let name = format!("sva_{stamp}");
    image::save_buffer(
        images.join(format!("{name}.png")),
        rgba,
        w,
        h,
        image::ColorType::Rgba8,
    )
    .map_err(|e| format!("png: {e}"))?;
    let mut text = String::new();
    for d in items {
        // Ultralytics rejects labels outside [0, 1]: clip to the frame and
        // drop boxes that collapse.
        let x1 = d.x.clamp(0.0, w as f32);
        let y1 = d.y.clamp(0.0, h as f32);
        let x2 = (d.x + d.w).clamp(0.0, w as f32);
        let y2 = (d.y + d.h).clamp(0.0, h as f32);
        if x2 - x1 < 2.0 || y2 - y1 < 2.0 {
            continue;
        }
        text.push_str(&format!(
            "{} {:.6} {:.6} {:.6} {:.6}\n",
            d.class,
            ((x1 + x2) * 0.5) / w as f32,
            ((y1 + y2) * 0.5) / h as f32,
            (x2 - x1) / w as f32,
            (y2 - y1) / h as f32
        ));
    }
    std::fs::write(labels.join(format!("{name}.txt")), text).map_err(|e| format!("label: {e}"))?;
    Ok(())
}

fn decode_sunpoint(
    outputs: &ort::session::SessionOutputs<'_>,
    target_w: f32,
    target_h: f32,
    settings: &crate::shared::Settings,
) -> Result<Vec<Detection>, String> {
    let (heat_shape, heat) = outputs["heat"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("heat: {e}"))?;
    let (box_shape, bx) = outputs["box"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("box: {e}"))?;
    let (offset_shape, offset) = outputs["offset"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("offset: {e}"))?;

    let heat_dims: Vec<usize> = heat_shape.iter().map(|&d| d.max(0) as usize).collect();
    let box_dims: Vec<usize> = box_shape.iter().map(|&d| d.max(0) as usize).collect();
    let offset_dims: Vec<usize> = offset_shape.iter().map(|&d| d.max(0) as usize).collect();
    if heat_dims.len() != 4 || box_dims.len() != 4 || offset_dims.len() != 4 {
        return Err("SunPoint: неожиданная размерность выходов".to_string());
    }

    let classes = heat_dims[1];
    let grid_h = heat_dims[2];
    let grid_w = heat_dims[3];
    if classes == 0 || grid_h == 0 || grid_w == 0 {
        return Err("SunPoint: пустые выходы".to_string());
    }
    if box_dims[1] != 4 || box_dims[2] != grid_h || box_dims[3] != grid_w {
        return Err("SunPoint: несовместимые размеры box".to_string());
    }
    if offset_dims[1] != 2 || offset_dims[2] != grid_h || offset_dims[3] != grid_w {
        return Err("SunPoint: несовместимые размеры offset".to_string());
    }

    let stride_x = target_w / grid_w as f32;
    let stride_y = target_h / grid_h as f32;
    let mut detections = Vec::new();

    let heat_at = |c: usize, y: usize, x: usize| heat[((c * grid_h) + y) * grid_w + x];
    let box_at = |c: usize, y: usize, x: usize| bx[((c * grid_h) + y) * grid_w + x];
    let offset_at = |c: usize, y: usize, x: usize| offset[((c * grid_h) + y) * grid_w + x];

    for c in 0..classes {
        for y in 0..grid_h {
            for x in 0..grid_w {
                let heat_logit = heat_at(c, y, x);
                let score = sigmoid(heat_logit);
                if score <= settings.confidence {
                    continue;
                }
                let mut is_peak = true;
                'peak: for yy in y.saturating_sub(1)..=(y + 1).min(grid_h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(grid_w - 1) {
                        if yy == y && xx == x {
                            continue;
                        }
                        if heat_at(c, yy, xx) > heat_logit {
                            is_peak = false;
                            break 'peak;
                        }
                    }
                }
                if !is_peak {
                    continue;
                }

                let center_x = (x as f32 + sigmoid(offset_at(0, y, x))) * stride_x;
                let center_y = (y as f32 + sigmoid(offset_at(1, y, x))) * stride_y;
                let left = softplus(box_at(0, y, x)) * stride_x;
                let top = softplus(box_at(1, y, x)) * stride_y;
                let right = softplus(box_at(2, y, x)) * stride_x;
                let bottom = softplus(box_at(3, y, x)) * stride_y;

                let x1 = (center_x - left).clamp(0.0, target_w);
                let y1 = (center_y - top).clamp(0.0, target_h);
                let x2 = (center_x + right).clamp(0.0, target_w);
                let y2 = (center_y + bottom).clamp(0.0, target_h);
                if x2 <= x1 || y2 <= y1 {
                    continue;
                }
                detections.push(Detection {
                    x: x1,
                    y: y1,
                    w: x2 - x1,
                    h: y2 - y1,
                    class: c,
                    confidence: score,
                });
            }
        }
    }

    nms_in_place(&mut detections, settings.nms);
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    detections.truncate(settings.max_detections.max(1));
    Ok(detections)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn resolve_layout(extent: usize, hint: usize, prefer_objectness: bool) -> (usize, bool) {
    if hint > 0 {
        if extent == hint + 5 {
            return (hint, true);
        }
        if extent == hint + 4 {
            return (hint, false);
        }
    }
    if prefer_objectness && extent > 5 {
        (extent - 5, true)
    } else {
        (extent.saturating_sub(4), false)
    }
}

fn decode_yolo(
    data: &[f32],
    dims: &[usize],
    class_hint: usize,
    yolo_objectness: bool,
    conf_threshold: f32,
    nms_threshold: f32,
    max_detections: usize,
) -> Vec<Detection> {
    if dims.len() < 2 {
        return Vec::new();
    }
    let rows = dims[dims.len() - 2];
    let cols = dims[dims.len() - 1];
    let mut detections = Vec::new();

    // Objectness учитываем только когда пользователь явно указал количество
    // классов (class_count > 0). При автоопределении (0) используем старую
    // логику, иначе модель с 6 компонентами (xywh+conf+class) примет одну
    // компоненту за классовую и слёжется на один класс.
    let use_objectness = class_hint > 0 && yolo_objectness;
    if cols == 6 && looks_like_xyxy(data, rows) {
        // Готовый XYXY-выход (x1, y1, x2, y2, confidence, class_id).
        for i in 0..rows {
            let det = &data[i * 6..i * 6 + 6];
            push_xyxy(&mut detections, det[0], det[1], det[2], det[3], det[4], det[5].round() as usize, conf_threshold);
        }
    } else if rows <= cols {
        // Feature-major: [components, anchors]
        let (classes, objectness) = resolve_layout(rows, class_hint, use_objectness);
        if classes > 0 {
            decode_feature_major(data, rows, cols, classes, objectness, conf_threshold, &mut detections);
        }
    } else {
        // Prediction-major: [anchors, components]
        let (classes, objectness) = resolve_layout(cols, class_hint, use_objectness);
        if classes > 0 {
            decode_prediction_major(data, rows, cols, classes, objectness, conf_threshold, &mut detections);
        }
    }

    nms_in_place(&mut detections, nms_threshold);
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    detections.truncate(max_detections.max(1));
    detections
}

fn looks_like_xyxy(data: &[f32], rows: usize) -> bool {
    if rows == 0 {
        return false;
    }
    let samples = rows.min(64);
    let step = (rows / samples).max(1);
    let mut considered = 0;
    let mut valid = 0;
    let mut integer_class = 0;
    let mut i = 0;
    while i < rows && considered < samples {
        let det = &data[i * 6..i * 6 + 6];
        if det.iter().all(|v| v.is_finite()) {
            considered += 1;
            if det[2] >= det[0] && det[3] >= det[1] {
                valid += 1;
            }
            let cls = det[5];
            if cls >= -1.0 && cls <= 10_000.0 && (cls - cls.round()).abs() <= 1e-3 {
                integer_class += 1;
            }
        }
        i += step;
    }
    considered > 0 && valid * 3 >= considered * 2 && integer_class * 4 >= considered * 3
}

fn push_cxcywh(
    out: &mut Vec<Detection>,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    confidence: f32,
    class: usize,
    threshold: f32,
) {
    if !confidence.is_finite()
        || confidence <= threshold
        || !cx.is_finite()
        || !cy.is_finite()
        || !w.is_finite()
        || !h.is_finite()
        || w <= 0.0
        || h <= 0.0
    {
        return;
    }
    out.push(Detection {
        x: cx - w * 0.5,
        y: cy - h * 0.5,
        w,
        h,
        class,
        confidence,
    });
}

fn push_xyxy(
    out: &mut Vec<Detection>,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    confidence: f32,
    class: usize,
    threshold: f32,
) {
    if !confidence.is_finite()
        || confidence <= threshold
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
        || x2 <= x1
        || y2 <= y1
    {
        return;
    }
    out.push(Detection {
        x: x1,
        y: y1,
        w: x2 - x1,
        h: y2 - y1,
        class,
        confidence,
    });
}

fn decode_feature_major(
    data: &[f32],
    components: usize,
    anchors: usize,
    classes: usize,
    objectness: bool,
    threshold: f32,
    out: &mut Vec<Detection>,
) {
    let class_base = if objectness { 5 } else { 4 };
    if components < class_base + classes {
        return;
    }
    for i in 0..anchors {
        let cx = data[i];
        let cy = data[anchors + i];
        let w = data[2 * anchors + i];
        let h = data[3 * anchors + i];
        let obj = if objectness { data[4 * anchors + i] } else { 1.0 };
        let mut best = 0.0f32;
        let mut best_class = 0usize;
        for c in 0..classes {
            let score = data[(class_base + c) * anchors + i];
            if score > best {
                best = score;
                best_class = c;
            }
        }
        push_cxcywh(out, cx, cy, w, h, obj * best, best_class, threshold);
    }
}

fn decode_prediction_major(
    data: &[f32],
    rows: usize,
    cols: usize,
    classes: usize,
    objectness: bool,
    threshold: f32,
    out: &mut Vec<Detection>,
) {
    let class_base = if objectness { 5 } else { 4 };
    if cols < class_base + classes {
        return;
    }
    for i in 0..rows {
        let det = &data[i * cols..i * cols + cols];
        let obj = if objectness { det[4] } else { 1.0 };
        let mut best = 0.0f32;
        let mut best_class = 0usize;
        for c in 0..classes {
            let score = det[class_base + c];
            if score > best {
                best = score;
                best_class = c;
            }
        }
        push_cxcywh(out, det[0], det[1], det[2], det[3], obj * best, best_class, threshold);
    }
}

pub fn nms_in_place(detections: &mut Vec<Detection>, threshold: f32) {
    if detections.is_empty() || threshold <= 0.0 || threshold >= 1.0 {
        return;
    }
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut keep: Vec<Detection> = Vec::with_capacity(detections.len());
    'outer: for det in detections.iter() {
        for kept in &keep {
            if kept.class == det.class && kept.iou(det) > threshold {
                continue 'outer;
            }
        }
        keep.push(*det);
    }
    *detections = keep;
}

/// Maps model-input coordinates back to captured-frame coordinates:
/// `frame = (model - offset) * scale`.
pub struct InputMap {
    pub sx: f32,
    pub sy: f32,
    pub ox: f32,
    pub oy: f32,
}

/// Resize an RGBA frame into a planar RGB f32 tensor (CHW, 0..1), either
/// stretched to the full input or letterboxed with gray padding.
pub fn rgba_to_chw_f32(
    src: &[u8],
    sw: u32,
    sh: u32,
    dw: usize,
    dh: usize,
    letterbox: bool,
    out: &mut [f32],
) -> InputMap {
    let sw = sw as usize;
    let sh = sh as usize;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || out.len() < 3 * dw * dh {
        return InputMap {
            sx: 1.0,
            sy: 1.0,
            ox: 0.0,
            oy: 0.0,
        };
    }

    if letterbox {
        let scale = (dw as f64 / sw as f64).min(dh as f64 / sh as f64);
        let inner_w = ((sw as f64 * scale).round() as usize).clamp(1, dw);
        let inner_h = ((sh as f64 * scale).round() as usize).clamp(1, dh);
        let pad_x = (dw - inner_w) / 2;
        let pad_y = (dh - inner_h) / 2;
        out.fill(114.0 / 255.0);
        resize_region(src, sw, sh, out, dw, dh, pad_x, pad_y, inner_w, inner_h);
        InputMap {
            sx: 1.0 / scale as f32,
            sy: 1.0 / scale as f32,
            ox: pad_x as f32,
            oy: pad_y as f32,
        }
    } else {
        resize_region(src, sw, sh, out, dw, dh, 0, 0, dw, dh);
        InputMap {
            sx: sw as f32 / dw as f32,
            sy: sh as f32 / dh as f32,
            ox: 0.0,
            oy: 0.0,
        }
    }
}

/// Bilinear resize of the whole source into the `[x0, y0, rw, rh]` region of
/// the destination plane.
#[allow(clippy::too_many_arguments)]
fn resize_region(
    src: &[u8],
    sw: usize,
    sh: usize,
    out: &mut [f32],
    out_w: usize,
    out_h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) {
    let plane = out_w * out_h;
    let x_ratio = sw as f64 / rw as f64;
    let y_ratio = sh as f64 / rh as f64;

    for dy in 0..rh {
        let sy = ((dy as f64 + 0.5) * y_ratio - 0.5).max(0.0);
        let sy0 = sy.floor() as usize;
        let sy1 = (sy0 + 1).min(sh - 1);
        let fy = sy - sy0 as f64;
        let row = y0 + dy;

        for dx in 0..rw {
            let sx = ((dx as f64 + 0.5) * x_ratio - 0.5).max(0.0);
            let sx0 = sx.floor() as usize;
            let sx1 = (sx0 + 1).min(sw - 1);
            let fx = sx - sx0 as f64;

            let p00 = (sy0 * sw + sx0) * 4;
            let p01 = (sy0 * sw + sx1) * 4;
            let p10 = (sy1 * sw + sx0) * 4;
            let p11 = (sy1 * sw + sx1) * 4;
            let column = x0 + dx;

            for c in 0..3 {
                let top = src[p00 + c] as f64 * (1.0 - fx) + src[p01 + c] as f64 * fx;
                let bottom = src[p10 + c] as f64 * (1.0 - fx) + src[p11 + c] as f64 * fx;
                let value = top * (1.0 - fy) + bottom * fy;
                out[c * plane + row * out_w + column] = (value / 255.0) as f32;
            }
        }
    }
}
