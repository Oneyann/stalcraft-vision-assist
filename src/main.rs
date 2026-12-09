#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod aim;
mod capture;
mod detector;
mod game_window;
mod macros;
mod overlay;
mod shared;
mod win_input;

use eframe::egui;
use shared::{Latest, ModelStatus, RawFrame, Shared, Stats};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

fn main() -> eframe::Result {
    // Режим perception-awareness: без этого Windows масштабирует окно
    // при высоком DPI, и координаты прицела перестанут совпадать с экраном.
    unsafe {
        let _ = windows::Win32::UI::WindowsAndMessaging::SetProcessDPIAware();
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 780.0])
            .with_min_inner_size([900.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        shared::WINDOW_TITLE,
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

struct App {
    shared: Arc<Shared>,
    settings: shared::Settings,
    texture: Option<egui::TextureHandle>,
    monitors: Vec<MonitorEntry>,
    monitor_error: String,
    windows: Vec<String>,
    recoil_note: String,
    last_config: String,
    pending_config: Option<(std::time::Instant, String)>,
}

struct MonitorEntry {
    name: String,
    width: u32,
    height: u32,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let shared = Shared::new();
        let latest = Arc::new(Latest::<RawFrame>::new());
        capture::spawn(shared.clone(), latest.clone());
        detector::spawn(shared.clone(), latest.clone());
        aim::spawn(shared.clone());
        overlay::spawn(shared.clone());
        macros::spawn();

        cc.egui_ctx.set_visuals(egui::Visuals::dark());

        let mut app = Self {
            shared,
            settings: shared::Settings::default(),
            texture: None,
            monitors: Vec::new(),
            monitor_error: String::new(),
            windows: Vec::new(),
            recoil_note: String::new(),
            last_config: String::new(),
            pending_config: None,
        };
        app.refresh_monitors();
        app.windows = game_window::list_windows();
        if let Some(list) = load_recoil_profiles() {
            app.settings.recoil_profiles = list;
        }
        let mut config_had_window_key = false;
        if let Ok(text) = std::fs::read_to_string(config_path()) {
            config_had_window_key = text.lines().any(|line| {
                line.split_once('=')
                    .map(|(key, _)| key.trim() == "game_window")
                    .unwrap_or(false)
            });
            app.settings.apply_text(&text);
        }
        app.settings.monitor_index = app
            .settings
            .monitor_index
            .min(app.monitors.len().saturating_sub(1));
        // Windowed games put their crosshair at the client centre, not at the
        // monitor centre: pick the game window automatically, but only while
        // the user has never made a choice (an empty saved value is a choice).
        if !config_had_window_key && app.settings.game_window.is_empty() {
            if let Some(title) = app
                .windows
                .iter()
                .find(|title| title.to_lowercase().contains("stalcraft"))
                .cloned()
            {
                app.settings.game_window = title;
            }
        }
        app.last_config = app.settings.to_text();
        app
    }

    fn refresh_monitors(&mut self) {
        match xcap::Monitor::all() {
            Ok(list) => {
                self.monitors = list
                    .iter()
                    .map(|m| MonitorEntry {
                        name: m.friendly_name().unwrap_or_else(|_| m.name().unwrap_or_default()),
                        width: m.width().unwrap_or(0),
                        height: m.height().unwrap_or(0),
                    })
                    .collect();
                self.monitor_error.clear();
            }
            Err(err) => {
                self.monitors.clear();
                self.monitor_error = err.to_string();
            }
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let stats: Stats = self.shared.stats.lock().unwrap().clone();
        let running = self.shared.running.load(Ordering::Relaxed);
        let paused = self.shared.paused.load(Ordering::Relaxed);

        ui.horizontal(|ui| {
            let (label, color) = if running {
                ("■ Стоп", egui::Color32::from_rgb(255, 90, 90))
            } else {
                ("▶ Старт", egui::Color32::from_rgb(90, 220, 120))
            };
            if ui
                .add(egui::Button::new(egui::RichText::new(label).color(color).strong()))
                .clicked()
            {
                self.shared.running.store(!running, Ordering::Relaxed);
            }

            let mut pause = paused;
            if ui
                .add_enabled(running, egui::Checkbox::new(&mut pause, "Пауза (F3)"))
                .changed()
            {
                self.shared.paused.store(pause, Ordering::Relaxed);
            }

            ui.separator();
            ui.label(format!("Захват: {:.0} fps", stats.capture_fps));
            ui.separator();
            ui.label(format!("Инференс: {:.1} мс ({:.0} fps)", stats.infer_ms, stats.infer_fps));
            ui.separator();
            ui.label(format!("Задержка: {:.0} мс", stats.latency_ms));
            ui.separator();
            ui.label(format!("Цели: {}", stats.detections));
            ui.separator();
            ui.colored_label(
                if stats.aim_status == "наведение" {
                    egui::Color32::from_rgb(90, 220, 120)
                } else {
                    egui::Color32::GRAY
                },
                if stats.aim_status.is_empty() {
                    "ожидание"
                } else {
                    stats.aim_status.as_str()
                },
            );

            if self.settings.sens_x_px_per_count <= 0.0
                && self.settings.sens_y_px_per_count <= 0.0
            {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 170, 60),
                    "⚠ не откалибровано",
                );
            }
            ui.separator();
            ui.label(format!(
                "ошибка {:.0},{:.0} · счётчики {:.0},{:.0} · кадр {:.0}мс{}",
                stats.aim_error.0,
                stats.aim_error.1,
                stats.aim_sent.0,
                stats.aim_sent.1,
                stats.aim_age_ms,
                if stats.firing { " · ОГОНЬ" } else { "" },
            ));

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Выход (F2)").clicked() {
                    self.shared.exit.store(true, Ordering::Relaxed);
                }
            });
        });
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        // Worker results and macro options must work even when the related
        // section is collapsed: egui does not run the body of a closed section.
        self.drain_worker_results();
        macros::set_dir(&self.settings.macro_dir);
        macros::set_options(self.settings.macro_loop, self.settings.macro_speed);
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(4.0);
            egui::CollapsingHeader::new("Модель")
                .default_open(true)
                .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.model_path)
                        .hint_text("путь к .onnx (можно перетащить файл в окно)")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    if ui.button("Выбрать .onnx…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("ONNX model", &["onnx"])
                            .pick_file()
                        {
                            self.settings.model_path = path.display().to_string();
                        }
                    }
                    if ui.button("Сбросить").clicked() {
                        self.settings.model_path.clear();
                    }
                    if ui
                        .button("⟳")
                        .on_hover_text("Перезагрузить модель")
                        .clicked()
                    {
                        self.shared.model_reload.fetch_add(1, Ordering::Relaxed);
                    }
                });
                if ui
                    .checkbox(&mut self.settings.use_gpu, "GPU (DirectML), при ошибке - CPU")
                    .changed()
                {
                    self.shared.model_reload.fetch_add(1, Ordering::Relaxed);
                }

                let status = self.shared.model.lock().unwrap().clone();
                match status {
                    ModelStatus::Empty => {
                        ui.colored_label(egui::Color32::GRAY, "Модель не выбрана");
                    }
                    ModelStatus::Loading(path) => {
                        ui.colored_label(egui::Color32::YELLOW, format!("Загрузка: {path}…"));
                    }
                    ModelStatus::Loaded(info) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(90, 220, 120),
                            format!("Загружена: {} [{}]", short_path(&info.path), info.device),
                        );
                        ui.label(format!("Вход: {:?}", info.input));
                        for (name, shape) in &info.outputs {
                            ui.label(format!("Выход «{name}»: {shape:?}"));
                        }
                    }
                    ModelStatus::Error(err) => {
                        ui.colored_label(egui::Color32::from_rgb(255, 100, 100), format!("Ошибка: {err}"));
                    }
                }
            });
            ui.separator();
            egui::CollapsingHeader::new("Захват")
                .default_open(true)
                .show(ui, |ui| {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("monitor")
                        .selected_text(
                            self.monitors
                                .get(self.settings.monitor_index)
                                .map(|m| format!("{} ({}×{})", m.name, m.width, m.height))
                                .unwrap_or_else(|| "монитор не выбран".to_string()),
                        )
                        .show_ui(ui, |ui| {
                            for (index, m) in self.monitors.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.settings.monitor_index,
                                    index,
                                    format!("{} ({}×{})", m.name, m.width, m.height),
                                );
                            }
                        });
                    if ui.button("⟳").clicked() {
                        self.refresh_monitors();
                    }
                });
                if !self.monitor_error.is_empty() {
                    ui.colored_label(egui::Color32::from_rgb(255, 100, 100), &self.monitor_error);
                }
                ui.horizontal(|ui| {
                    ui.label("Центр прицела:");
                    egui::ComboBox::from_id_salt("game_window")
                        .selected_text(if self.settings.game_window.is_empty() {
                            "центр монитора".to_string()
                        } else {
                            self.settings.game_window.clone()
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.game_window,
                                String::new(),
                                "центр монитора",
                            );
                            for title in &self.windows {
                                ui.selectable_value(
                                    &mut self.settings.game_window,
                                    title.clone(),
                                    title,
                                );
                            }
                        });
                    if ui.button("⟳").clicked() {
                        self.windows = game_window::list_windows();
                    }
                });
                ui.label(
                    egui::RichText::new(
                        "Выбери окно игры, если игра в оконном режиме: перекрестие берётся из центра её клиентской области.",
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
                ui.add(egui::Slider::new(&mut self.settings.capture_fps, 5..=240).text("FPS захвата"));
                ui.checkbox(&mut self.settings.overlay_enabled, "Оверлей поверх экрана (отладка)");
                ui.checkbox(
                    &mut self.settings.collect_enabled,
                    "Собирать спорные кадры для дообучения",
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.collect_dir)
                        .hint_text("папка датасета")
                        .desired_width(f32::INFINITY),
                );
                ui.label(
                    egui::RichText::new(format!(
                        "F4 - кадр с разметкой · F5 - кадр-негатив → {}",
                        self.settings.collect_dir
                    ))
                    .small()
                    .color(egui::Color32::GRAY),
                );
                ui.label(
                    egui::RichText::new("Игра должна быть в оконном/безрамочном режиме")
                        .small()
                        .color(egui::Color32::GRAY),
                );
            });
            ui.separator();
            egui::CollapsingHeader::new("Детектор")
                .default_open(false)
                .show(ui, |ui| {
                ui.add(egui::Slider::new(&mut self.settings.confidence, 0.05..=0.95).text("Порог уверенности"));
                ui.add(egui::Slider::new(&mut self.settings.nms, 0.1..=0.9).text("Порог NMS"));
                ui.add(egui::Slider::new(&mut self.settings.max_detections, 1..=300).text("Макс. детекций"));
                ui.horizontal(|ui| {
                    ui.label("Классов в модели (0 = авто):");
                    ui.add(egui::DragValue::new(&mut self.settings.class_count).range(0..=1000));
                });
                ui.add(egui::Slider::new(&mut self.settings.detection_size, 160..=1280).text("Размер входа (если динамический)"));
                ui.checkbox(&mut self.settings.letterbox, "Letterbox (сохранять пропорции, как при обучении YOLO)");
                ui.checkbox(
                    &mut self.settings.yolo_objectness,
                    "YOLOv5 objectness (5+nc выход, умножать уверенность на obj)",
                );
            });
            ui.separator();
            egui::CollapsingHeader::new("Фильтр ложных объектов")
                .default_open(false)
                .show(ui, |ui| {
                ui.add(
                    egui::Slider::new(&mut self.settings.min_box_height_percent, 0.5..=15.0)
                        .text("Мин. высота, % экрана"),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.max_box_height_percent, 20.0..=100.0)
                        .text("Макс. высота, % экрана"),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.min_box_aspect, 0.05..=1.0)
                        .text("Мин. ширина/высота"),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.max_box_aspect, 0.3..=3.0)
                        .text("Макс. ширина/высота"),
                );
                ui.label(
                    egui::RichText::new("Рамки других классов и непохожие на игрока отбрасываются")
                        .small()
                        .color(egui::Color32::GRAY),
                );
                ui.checkbox(
                    &mut self.settings.temporal_enabled,
                    "Временной фильтр + адаптация порогов во время игры",
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.temporal_new_conf_boost, 0.0..=0.4)
                        .text("Доп. порог для новой цели"),
                );
            });
            ui.separator();
            egui::CollapsingHeader::new("Цель")
                .default_open(true)
                .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Класс головы:");
                    ui.add(egui::DragValue::new(&mut self.settings.head_class).range(0..=999));
                    ui.label("Класс тела:");
                    ui.add(egui::DragValue::new(&mut self.settings.body_class).range(0..=999));
                });
                ui.label(
                    egui::RichText::new("Модель test_v16i_b: 0 = голова, 1 = тело/броня")
                        .small()
                        .color(egui::Color32::GRAY),
                );
                ui.checkbox(&mut self.settings.prefer_head, "Приоритет головы");
                ui.add(egui::Slider::new(&mut self.settings.body_y_offset, -0.5..=0.5).text("Смещение точки по телу (0 = верх корпуса)"));
                ui.add(egui::Slider::new(&mut self.settings.fov_percent, 5.0..=100.0).text("FOV, % экрана"));
                ui.horizontal(|ui| {
                    ui.label("Кнопка наведения:");
                    egui::ComboBox::from_id_salt("trigger")
                        .selected_text(match self.settings.trigger_button {
                            1 => "ПКМ",
                            2 => "Боковая мышь",
                            3 => "Alt",
                            4 => "Всегда",
                            _ => "ЛКМ",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.settings.trigger_button, 0, "ЛКМ");
                            ui.selectable_value(&mut self.settings.trigger_button, 1, "ПКМ");
                            ui.selectable_value(&mut self.settings.trigger_button, 2, "Боковая мышь");
                            ui.selectable_value(&mut self.settings.trigger_button, 3, "Alt");
                            ui.selectable_value(&mut self.settings.trigger_button, 4, "Всегда");
                        });
                });
                ui.checkbox(&mut self.settings.aim_in_active_window, "Наводить при активном окне программы (тест)");
            });
            ui.separator();
            egui::CollapsingHeader::new("Движение")
                .default_open(true)
                .show(ui, |ui| {
                ui.checkbox(&mut self.settings.wind_enabled, "Wind mouse");
                if self.settings.wind_enabled {
                    ui.add(egui::Slider::new(&mut self.settings.wind_g, 0.0..=30.0).text("G"));
                    ui.add(egui::Slider::new(&mut self.settings.wind_w, 0.0..=20.0).text("W"));
                    ui.add(egui::Slider::new(&mut self.settings.wind_m, 0.5..=30.0).text("M"));
                    ui.add(egui::Slider::new(&mut self.settings.wind_d, 1.0..=50.0).text("D"));
                } else {
                    ui.add(
                        egui::Slider::new(&mut self.settings.aim_speed, 0.05..=1.0)
                            .text("Доля поправки за кадр"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.settings.deadzone_px, 4.0..=40.0)
                            .text("Мёртвая зона, px"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.settings.max_step, 1.0..=60.0)
                            .text("Лимит за кадр"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.settings.step_per_tick, 1.0..=4.0)
                            .text("Счётчиков за тик (плавность)"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.settings.lead_ms, 0.0..=200.0)
                            .text("Упреждение, мс"),
                    );
                }
            });
            ui.separator();
            egui::CollapsingHeader::new("Отдача (anti-recoil) по оружию")
                .default_open(false)
                .show(ui, |ui| {
                ui.checkbox(
                    &mut self.settings.anti_recoil_enabled,
                    "Тянуть вниз при стрельбе без видимой цели",
                );
                // F9 in game changes this index; everything below edits that profile.
                let mut selected = self
                    .shared
                    .active_profile
                    .load(Ordering::Relaxed)
                    .min(self.settings.recoil_profiles.len().saturating_sub(1));
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Профиль:");
                    egui::ComboBox::from_id_salt("recoil_profile")
                        .selected_text(
                            self.settings
                                .recoil_profiles
                                .get(selected)
                                .map(|p| p.name.clone())
                                .unwrap_or_else(|| "нет".to_string()),
                        )
                        .show_ui(ui, |ui| {
                            for (index, profile) in self.settings.recoil_profiles.iter().enumerate() {
                                ui.selectable_value(&mut selected, index, &profile.name);
                            }
                        });
                    if ui.button("＋").on_hover_text("Добавить оружие").clicked() {
                        let name = format!("Оружие {}", self.settings.recoil_profiles.len() + 1);
                        self.settings.recoil_profiles.push(shared::RecoilProfile {
                            name,
                            ..Default::default()
                        });
                        selected = self.settings.recoil_profiles.len() - 1;
                        changed = true;
                    }
                    if ui
                        .add_enabled(self.settings.recoil_profiles.len() > 1, egui::Button::new("−"))
                        .on_hover_text("Удалить профиль")
                        .clicked()
                    {
                        self.settings.recoil_profiles.remove(selected);
                        selected = selected.min(self.settings.recoil_profiles.len() - 1);
                        changed = true;
                    }
                    ui.label(
                        egui::RichText::new("F9 - следующее оружие")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                });
                if selected != self.shared.active_profile.load(Ordering::Relaxed) {
                    self.shared.active_profile.store(selected, Ordering::Relaxed);
                }
                if let Some(profile) = self.settings.recoil_profiles.get_mut(selected) {
                    changed |= ui
                        .add(egui::TextEdit::singleline(&mut profile.name).hint_text("название оружия"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut profile.pull, 0.0..=300.0).text("Тяга, счётчиков/с"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut profile.strength, 0.1..=2.0).text("Сила"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut profile.ramp_ms, 0.0..=600.0).text("Разгон, мс"))
                        .changed();
                }
                if changed {
                    save_recoil_profiles(&self.settings.recoil_profiles);
                }
                let measuring = self.shared.measure_recoil.load(Ordering::Relaxed);
                ui.horizontal(|ui| {
                    let ready = self.shared.running.load(Ordering::Relaxed)
                        && !measuring
                        && !self.shared.calibrating.load(Ordering::Relaxed);
                    if ui
                        .add_enabled(ready, egui::Button::new("Замерить отдачу"))
                        .on_hover_text("Стреляй в стену, не двигая мышь, пока идёт замер")
                        .clicked()
                    {
                        self.recoil_note.clear();
                        self.shared.measure_recoil.store(true, Ordering::Relaxed);
                    }
                    if measuring {
                        ui.label("замер… держи огонь, мышь не двигай");
                    }
                });
                if !self.recoil_note.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.recoil_note)
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                }
                ui.label(
                    egui::RichText::new(
                        "Стреляй в стену: ползёт вверх - увеличь тягу, вниз - уменьши. При видимой цели aim сам гасит отдачу.",
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
            });
            ui.separator();
            egui::CollapsingHeader::new("Калибровка чувствительности")
                .default_open(false)
                .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let busy = self.shared.calibrating.load(Ordering::Relaxed);
                    if ui
                        .add_enabled(!busy, egui::Button::new("Калибровать"))
                        .on_hover_text("Сначала «Старт», затем наведись на игрока в игре")
                        .clicked()
                    {
                        self.shared.calibrating.store(true, Ordering::Relaxed);
                    }
                    ui.label(
                        if self.settings.sens_x_px_per_count > 0.0
                            || self.settings.sens_y_px_per_count > 0.0
                        {
                            format!(
                                "X {:.3} · Y {:.3} px/счётчик",
                                self.settings.sens_x_px_per_count, self.settings.sens_y_px_per_count
                            )
                        } else {
                            "не измерено".to_string()
                        },
                    );
                });
                ui.label(
                    egui::RichText::new(
                        "Программа сама отправит пробные движения и измерит отклик игры. 0 = старый режим.",
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
            });
            ui.separator();
            self.section_macros(ui);

            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .button("Сбросить настройки")
                    .on_hover_text("Путь к модели и профили отдачи сохраняются")
                    .clicked()
                {
                    let model = self.settings.model_path.clone();
                    let profiles = self.settings.recoil_profiles.clone();
                    self.settings = shared::Settings::default();
                    self.settings.model_path = model;
                    self.settings.recoil_profiles = profiles;
                    self.shared.active_profile.store(0, Ordering::Relaxed);
                }
                if ui.button("Открыть папку конфигов").clicked() {
                    let _ = std::fs::create_dir_all(config_dir());
                    let _ = std::process::Command::new("explorer")
                        .arg(config_dir())
                        .spawn();
                }
            });

            ui.separator();
            ui.label(
                egui::RichText::new("F2 - выход · F3 - пауза · F4/F5 - сбор данных · F6/F8 - макросы · F9 - профиль отдачи")
                    .small()
                    .color(egui::Color32::GRAY),
            );
            ui.add_space(8.0);
        });
    }

    /// Results produced by the worker threads. Taken outside the collapsible
    /// sections so a closed section can never delay them.
    fn drain_worker_results(&mut self) {
        if let Some((mx, my)) = self.shared.stats.lock().unwrap().calibrated_sens.take() {
            self.settings.sens_x_px_per_count = mx;
            self.settings.sens_y_px_per_count = my;
        }
        if let Some(px) = self.shared.stats.lock().unwrap().recoil_measured_px.take() {
            // Recoil is vertical, so it uses the vertical sensitivity.
            let sens = self.settings.sens_y_px_per_count;
            let index = self
                .shared
                .active_profile
                .load(Ordering::Relaxed)
                .min(self.settings.recoil_profiles.len().saturating_sub(1));
            if sens > 0.005 {
                let counts = (px / sens).clamp(0.0, 300.0);
                if let Some(profile) = self.settings.recoil_profiles.get_mut(index) {
                    profile.pull = counts;
                }
                self.settings.anti_recoil_enabled = true;
                self.recoil_note = if px < 5.0 {
                    "отдача почти не обнаружена: держи огонь всё время замера и не двигай мышь"
                        .to_string()
                } else {
                    format!("отдача ≈ {px:.0} px/с = {counts:.0} счётчиков/с — профиль обновлён")
                };
                save_recoil_profiles(&self.settings.recoil_profiles);
            } else {
                self.recoil_note = format!(
                    "отдача ≈ {px:.0} px/с. Сначала откалибруй чувствительность, чтобы перевести в счётчики."
                );
            }
        }
    }

    fn section_macros(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Макросы (запись и повтор)")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let recording = macros::is_recording();
                    if ui
                        .button(if recording { "■ Стоп записи (F6)" } else { "● Запись (F6)" })
                        .clicked()
                    {
                        macros::toggle_record();
                    }
                    if ui.button("▶ Повтор последнего").clicked() {
                        macros::play_last();
                    }
                    if ui.button("■ Стоп (F8)").clicked() {
                        macros::stop_play();
                    }
                });
                if macros::is_recording() {
                    ui.label(format!("записано событий: {}", macros::event_count()));
                }
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.macro_dir)
                        .hint_text("папка макросов")
                        .desired_width(f32::INFINITY),
                );
                ui.checkbox(&mut self.settings.macro_loop, "Повторять по кругу");
                ui.add(egui::Slider::new(&mut self.settings.macro_speed, 0.25..=2.0).text("Скорость"));
                ui.label(
                    egui::RichText::new(macros::status())
                        .small()
                        .color(egui::Color32::GRAY),
                );
                ui.label(
                    egui::RichText::new(
                        "Записываются клавиши, кнопки мыши и движение мыши. Файлы .txt в папке макросов.",
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
            });
    }

    /// Recent aim error over time: the fastest way to see whether the loop
    /// settles or oscillates.
    fn error_graph(&mut self, ui: &mut egui::Ui) {
        let stats = self.shared.stats.lock().unwrap().clone();
        let height = 90.0;
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), height),
            egui::Sense::hover(),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(18, 18, 22));
        let center_y = rect.center().y;
        painter.line_segment(
            [
                egui::pos2(rect.left(), center_y),
                egui::pos2(rect.right(), center_y),
            ],
            egui::Stroke::new(1.0, egui::Color32::DARK_GRAY),
        );
        if stats.error_history.len() < 2 {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "график ошибки появится при наведении",
                egui::FontId::proportional(12.0),
                egui::Color32::GRAY,
            );
            return;
        }
        let mut max = 10.0f32;
        for (x, y) in &stats.error_history {
            max = max.max(x.abs()).max(y.abs());
        }
        let count = stats.error_history.len();
        let plot = |pick: fn(&(f32, f32)) -> f32, color: egui::Color32| {
            let points: Vec<egui::Pos2> = stats
                .error_history
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let x = rect.left() + rect.width() * index as f32 / (count - 1) as f32;
                    let y = center_y - pick(value) / max * (rect.height() / 2.0 - 4.0);
                    egui::pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(points, egui::Stroke::new(1.2, color)));
        };
        plot(|e| e.0, egui::Color32::from_rgb(255, 110, 110));
        plot(|e| e.1, egui::Color32::from_rgb(110, 170, 255));
        painter.text(
            rect.left_top() + egui::vec2(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            format!("±{max:.0} px   X красный · Y синий"),
            egui::FontId::monospace(11.0),
            egui::Color32::GRAY,
        );
    }

    fn preview(&mut self, ui: &mut egui::Ui) {
        let preview = self.shared.preview.lock().unwrap().clone();
        let Some(frame) = preview else {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("Нажмите «Старт», чтобы начать захват экрана")
                        .color(egui::Color32::GRAY),
                );
            });
            return;
        };

        let avail = ui.available_size();
        let scale = (avail.x / frame.width as f32)
            .min(avail.y / frame.height as f32)
            .max(0.05);
        let size = egui::vec2(frame.width as f32 * scale, frame.height as f32 * scale);
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());

        let color = egui::ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );
        match &mut self.texture {
            Some(texture) if texture.resolution() == [frame.width as usize, frame.height as usize] => {
                texture.set(color, egui::TextureOptions::LINEAR);
            }
            _ => {
                self.texture = Some(ui.ctx().load_texture(
                    "preview",
                    color,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        let texture_id = self.texture.as_ref().unwrap().id();
        ui.painter().image(
            texture_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );

        let (frame_w, frame_h) = {
            let stats = self.shared.stats.lock().unwrap();
            stats.frame_size
        };
        if frame_w == 0 || frame_h == 0 {
            return;
        }
        let sx = rect.width() / frame_w as f32;
        let sy = rect.height() / frame_h as f32;
        let stats = self.shared.stats.lock().unwrap().clone();
        let painter = ui.painter();

        if let Some(set) = self.shared.detections.lock().unwrap().clone() {
            for det in &set.items {
                let box_rect = egui::Rect::from_min_size(
                    rect.min + egui::vec2(det.x * sx, det.y * sy),
                    egui::vec2(det.w * sx, det.h * sy),
                );
                let color = if det.class == self.settings.head_class {
                    egui::Color32::from_rgb(255, 90, 90)
                } else if det.class == self.settings.body_class {
                    egui::Color32::from_rgb(90, 190, 255)
                } else {
                    egui::Color32::from_rgb(140, 255, 140)
                };
                painter.rect_stroke(
                    box_rect,
                    egui::CornerRadius::ZERO,
                    egui::Stroke::new(1.5, color),
                    egui::StrokeKind::Outside,
                );
                painter.text(
                    box_rect.left_top(),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{} {:.2}", det.class, det.confidence),
                    egui::FontId::monospace(11.0),
                    color,
                );
            }
        }

        // Same centre as the aim loop: game window client area, or monitor.
        let (fcx, fcy) = {
            let stats = self.shared.stats.lock().unwrap();
            aim::aim_center(
                &self.settings,
                stats.frame_size.0,
                stats.frame_size.1,
                stats.frame_origin,
            )
        };
        let center = rect.min + egui::vec2(fcx as f32 * sx, fcy as f32 * sy);
        let fov = (self.settings.fov_percent / 100.0).max(0.01);
        let radius = rect.width().min(rect.height()) / 2.0 * fov;
        painter.add(egui::Shape::ellipse_stroke(
            center,
            egui::vec2(radius, radius),
            egui::Stroke::new(1.0, egui::Color32::from_rgb(0, 255, 130)),
        ));
        let cross = egui::Stroke::new(1.0, egui::Color32::from_rgb(0, 255, 130));
        painter.line_segment(
            [center - egui::vec2(8.0, 0.0), center + egui::vec2(8.0, 0.0)],
            cross,
        );
        painter.line_segment(
            [center - egui::vec2(0.0, 8.0), center + egui::vec2(0.0, 8.0)],
            cross,
        );

        // Point the aim worker is currently pulling towards.
        if let Some((tx, ty)) = stats.target {
            painter.circle_filled(
                rect.min + egui::vec2(tx * sx, ty * sy),
                4.0,
                egui::Color32::YELLOW,
            );
        }

        if !stats.capture_error.is_empty() {
            ui.colored_label(egui::Color32::from_rgb(255, 100, 100), stats.capture_error);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if self.shared.is_exiting() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        // Drop an .onnx file anywhere on the window to load it.
        let dropped: Vec<egui::DroppedFileHandle> = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            let path = file.path();
            if path
                .extension()
                .map(|ext| ext.eq_ignore_ascii_case("onnx"))
                .unwrap_or(false)
            {
                self.settings.model_path = path.display().to_string();
            }
        }

        // Publish the interface's working copy to the worker threads:
        // lock-free atomic swap, no per-tick cloning of the whole struct.
        self.shared.settings.store_settings(self.settings.clone());
        // Persist whenever something actually changed: debounced (sliders
        // change every frame) and atomic (a crash mid-write must not leave a
        // truncated config).
        let config = self.settings.to_text();
        if config != self.last_config {
            self.pending_config = Some((std::time::Instant::now(), config));
        }
        if let Some((at, text)) = &self.pending_config {
            if at.elapsed() >= Duration::from_millis(300) {
                if save_config_atomic(text) {
                    self.last_config = text.clone();
                    self.pending_config = None;
                } else {
                    self.pending_config = Some((std::time::Instant::now(), text.clone()));
                }
            }
        }

        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui);
            ui.add_space(4.0);
        });
        egui::Panel::left("side")
            .resizable(true)
            .default_size(360.0)
            .show(ui, |ui| self.side_panel(ui));
        egui::Panel::bottom("aim_graph").show(ui, |ui| self.error_graph(ui));
        egui::CentralPanel::default().show(ui, |ui| self.preview(ui));

        let running = self.shared.running.load(Ordering::Relaxed);
        ctx.request_repaint_after(Duration::from_millis(if running { 16 } else { 200 }));
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.shared.exit.store(true, Ordering::Relaxed);
        macros::shutdown();
        if let Some((_, text)) = self.pending_config.take() {
            save_config_atomic(&text);
        }
    }
}

fn save_config_atomic(text: &str) -> bool {
    let path = config_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_err() {
        return false;
    }
    std::fs::rename(&tmp, &path).is_ok()
}

fn profiles_path() -> std::path::PathBuf {
    config_dir().join("recoil_profiles.txt")
}

fn config_path() -> std::path::PathBuf {
    config_dir().join("config.txt")
}

fn config_dir() -> std::path::PathBuf {
    std::env::var("APPDATA")
        .map(|p| std::path::PathBuf::from(p).join("stalzone_vision_assist"))
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
}

fn load_recoil_profiles() -> Option<Vec<shared::RecoilProfile>> {
    let text = std::fs::read_to_string(profiles_path()).ok()?;
    let mut list = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() < 4 {
            continue;
        }
        list.push(shared::RecoilProfile {
            name: parts[0].to_string(),
            pull: parts[1].parse().unwrap_or(60.0),
            strength: parts[2].parse().unwrap_or(1.0),
            ramp_ms: parts[3].parse().unwrap_or(150.0),
        });
    }
    if list.is_empty() { None } else { Some(list) }
}

fn save_recoil_profiles(list: &[shared::RecoilProfile]) {
    let path = profiles_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut text = String::from("# name|pull|strength|ramp_ms\n");
    for profile in list {
        text.push_str(&format!(
            "{}|{:.2}|{:.2}|{:.0}\n",
            profile.name.replace('|', " "),
            profile.pull,
            profile.strength,
            profile.ramp_ms
        ));
    }
    let _ = std::fs::write(path, text);
}

fn short_path(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}
