use super::*;
use sim_core::WorldSnapshot;
use std::path::Path;

struct Slot {
    file: PathBuf,
    text: String,
    ok: bool,
    updated: Option<std::time::SystemTime>,
}
#[derive(Default)]
pub(crate) struct SessionUi {
    pub(super) switch: Option<CareerMode>,
    pub(super) notice: String,
    pub(super) quitting: bool,
    pub(crate) confirmed: bool,
    listed: Option<Vec<Slot>>,
    open: bool,
}

impl SessionUi {
    pub(super) fn invalidate(&mut self) {
        self.listed = None;
        self.open = false;
        self.switch = None;
    }
    pub(super) fn modal(&self) -> bool {
        self.switch.is_some() || self.quitting || self.open
    }
}

fn flight_file(p: &Path) -> bool {
    p.file_name().and_then(|s| s.to_str()).is_some_and(|s| {
        ["flight_", "quicksave.", "quicksave-", "resume-"]
            .iter()
            .any(|prefix| s.starts_with(prefix))
            && (s.ends_with(".toml") || s.ends_with(".bak"))
    })
}

impl OrbitalSimApp {
    fn scan_slots(&self) -> Vec<Slot> {
        let mut slots = vec![];
        let files = match std::fs::read_dir(self.data_dir.join("saves")) {
            Ok(d) => d,
            Err(_) => return slots,
        };
        let aliases = WorldSnapshot::load_part_renames(&self.catalog);
        for f in files.flatten() {
            let file = f.path();
            if !flight_file(&file) || !f.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            let updated = f.metadata().and_then(|m| m.modified()).ok();
            let caption = file.file_name().unwrap().to_string_lossy();
            let (ok, text) = match aliases
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|a| WorldSnapshot::load_for_catalog(&file, &self.catalog, a))
            {
                Ok((s, _)) => {
                    let mode = s.career.as_ref().map_or(CareerMode::Sandbox, |c| c.mode);
                    (
                        mode == self.career.mode && !(s.practice && mode == CareerMode::Career),
                        format!(
                            "{caption}  ·  {:?}  ·  {} / {}  ·  T+{:.1} s",
                            mode, s.body_id, s.vessel.name, s.mission_time_s
                        ),
                    )
                }
                Err(e) => (false, format!("{caption}  ·  {e}")),
            };
            slots.push(Slot {
                file,
                text,
                ok,
                updated,
            });
        }
        slots.sort_by(|a, b| b.updated.cmp(&a.updated).then(a.file.cmp(&b.file)));
        slots
    }

    pub(crate) fn continue_last(&mut self, backup: bool) -> Result<(), String> {
        let file = self
            .scan_slots()
            .into_iter()
            .find(|s| s.ok && (s.file.extension().is_some_and(|x| x == "bak") == backup))
            .ok_or("No compatible flight in this profile")?
            .file;
        self.load_slot(&file)
    }

    pub(super) fn slot_actions(&mut self, ui: &mut egui::Ui) {
        if ui
            .small_button("Продолжить")
            .on_hover_text("Последний полёт текущего профиля")
            .clicked()
        {
            if let Err(e) = self.continue_last(false) {
                self.toast_message = e;
                self.session_ui.open = true;
            }
        }
        if ui.small_button("Слоты").clicked() {
            self.session_ui.listed = None;
            self.session_ui.open = true;
        }
    }

    pub(super) fn session_dialogs(&mut self, ctx: &egui::Context) {
        if self.session_ui.open {
            if self.session_ui.listed.is_none() {
                self.session_ui.listed = Some(self.scan_slots());
            }
            let mut selected = None;
            let mut open = true;
            egui::Window::new("Сохранения и резервные копии").open(&mut open)
                .default_width(510.).collapsible(false).show(ctx,|ui|{
                ui.label("Выбери полёт своего профиля. Загрузка копии оставляет исходный файл без изменений.");
                if ui.button("Обновить").clicked(){self.session_ui.listed=None;}
                egui::ScrollArea::vertical().max_height(380.).show(ui,|ui|{
                    for slot in self.session_ui.listed.iter().flatten(){
                        if ui.add_enabled(slot.ok,egui::Button::new(&slot.text)).clicked(){selected=Some(slot.file.clone());}
                    }
                    if self.session_ui.listed.as_ref().is_some_and(Vec::is_empty){ui.label("Нет сохранений");}
                });
                ui.label(&self.toast_message);
            });
            self.session_ui.open = open;
            if let Some(path) = selected {
                match self.load_slot(&path) {
                    Ok(()) => self.session_ui.invalidate(),
                    Err(e) => self.toast_message = e,
                }
            }
        }
        if !self.session_ui.notice.is_empty() {
            egui::Window::new("Восстановление данных")
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.label(&self.session_ui.notice);
                    if ui.button("Понятно").clicked() {
                        self.session_ui.notice.clear();
                    }
                });
        }
        if !self.session_ui.quitting && self.session_ui.switch.is_none() {
            return;
        }
        let quit = self.session_ui.quitting;
        let mut save = false;
        let mut discard = false;
        let mut cancel = false;
        egui::Modal::new(egui::Id::new("preserve-flight")).show(ctx,|ui|{
            ui.set_max_width(425.);
            ui.heading(if quit {"Завершить полёт?"}else{"Сменить профиль?"});
            ui.label("В полёте могут быть несохранённые изменения. Текущий мир и точка отмены запуска будут сохранены вместе.");
            ui.label(&self.toast_message);
            if ui.button(if quit {"Сохранить и выйти"}else{"Сохранить и сменить"}).clicked(){save=true;}
            if quit && ui.button("Выйти без сохранения").clicked(){discard=true;}
            if ui.button("Остаться").clicked(){cancel=true;}
        });
        if cancel {
            self.session_ui.quitting = false;
            self.session_ui.switch = None;
            return;
        }
        if save && !quit {
            if let Some(mode) = self.session_ui.switch {
                if let Err(e) = self.set_mode(mode) {
                    self.toast_message = e;
                }
            }
        } else if save || discard {
            if save {
                if let Err(e) = self.quick_save().and_then(|_| self.persist_profile()) {
                    self.toast_message = e;
                    return;
                }
            }
            self.session_ui.confirmed = true;
            self.session_ui.quitting = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}
