//! Profile transitions are staged against a complete, validated candidate.
//! The outgoing profile is durable before the active-profile marker changes.
use super::*;
use sim_core::WorldSnapshot;
use std::path::Path;

pub(super) fn key(mode: CareerMode) -> &'static str {
    if mode == CareerMode::Career {
        "career"
    } else {
        "sandbox"
    }
}

pub(super) fn quick(data: &Path, mode: CareerMode) -> PathBuf {
    let recovered = data.join(format!("saves/quicksave-{}-recovered.toml", key(mode)));
    if recovered.exists() {
        return recovered;
    }
    if mode == CareerMode::Career {
        let own = data.join("saves/quicksave-career.toml");
        let legacy = WorldSnapshot::quicksave_path(data);
        if !own.exists()
            && WorldSnapshot::load_from_path(&legacy)
                .is_ok_and(|s| s.career.is_some_and(|c| c.mode == mode))
        {
            return legacy;
        }
        own
    } else {
        WorldSnapshot::quicksave_path(data)
    }
}

struct Ready {
    world: SimWorld,
    checkpoint: Option<sessions::Checkpoint>,
    career: CareerState,
    notices: Vec<String>,
}

impl OrbitalSimApp {
    fn resume_path(&self, mode: CareerMode) -> PathBuf {
        self.data_dir
            .join("saves")
            .join(format!("resume-{}.toml", key(mode)))
    }

    fn set_active(&self, mode: CareerMode) -> Result<(), String> {
        let dir = self.data_dir.join("saves");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let temp = dir.join(format!(".active-profile.{}", std::process::id()));
        std::fs::write(&temp, key(mode))
            .and_then(|_| std::fs::rename(temp, dir.join("active-profile")))
            .map_err(|e| e.to_string())
    }

    pub(super) fn persist_profile(&self) -> Result<(), String> {
        if self.tour_return.is_some() || self.demo.is_some() {
            return Ok(());
        }
        let mode = self.career.mode;
        let name = if mode == CareerMode::Career {
            "campaign.toml"
        } else {
            "sandbox.toml"
        };
        self.career
            .save_atomic(&self.data_dir.join("saves").join(name))?;
        self.set_active(mode)
    }

    /// A rescued flight gets its own quick slot. Never rotate a broken or
    /// migrated source over the good backup, even after restarting the app.
    pub(crate) fn quick_save(&mut self) -> Result<(), String> {
        let path = self.quicksave_path.clone();
        let mode = self.career.mode;
        if path.try_exists().map_err(|e| e.to_string())? {
            let aliases = WorldSnapshot::load_part_renames(&self.catalog)?;
            let previous = WorldSnapshot::load_for_catalog(&path, &self.catalog, &aliases);
            if !previous.is_ok_and(|(s, notes)| {
                notes.is_empty()
                    && s.format_version != 1
                    && s.career.as_ref().is_some_and(|c| c.mode == mode)
            }) {
                let fresh = self
                    .data_dir
                    .join(format!("saves/quicksave-{}-recovered.toml", key(mode)));
                self.save_slot(&fresh)?;
                self.quicksave_path = fresh;
                return Ok(());
            }
        }
        self.save_slot(&path)
    }

    pub(super) fn forget_resume(&mut self) {
        let path = self.resume_path(self.career.mode);
        if path.is_file() {
            if let Err(e) = std::fs::rename(&path, path.with_extension("bak")) {
                self.toast_message = format!("Cannot retire previous flight: {e}");
            }
        }
    }

    pub(crate) fn can_credit(&self) -> bool {
        self.career.mode == CareerMode::Sandbox
            || self.world.as_ref().is_some_and(SimWorld::can_credit)
    }

    fn prepare_slot(&self, path: &Path, profile: &CareerState) -> Result<Ready, String> {
        let aliases = WorldSnapshot::load_part_renames(&self.catalog)?;
        let (mut snap, mut notices) =
            WorldSnapshot::load_for_catalog(path, &self.catalog, &aliases)?;
        let mut checkpoint = snap.checkpoint.take().map(|c| *c);
        if let Some(cp) = &mut checkpoint {
            cp.career.sync_catalog(&self.catalog)?;
            self.catalog
                .validate_vessel(&cp.design)
                .map_err(|e| e.to_string())?;
            if cp.career.mode != profile.mode
                || [&cp.after]
                    .into_iter()
                    .chain(cp.before.as_ref())
                    .any(|w| w.career.as_ref().is_some_and(|c| c.mode != profile.mode))
            {
                return Err("Launch receipt belongs to a different profile".into());
            }
        }
        let mut career = match snap.career.take() {
            Some(c) if c.mode != profile.mode => {
                return Err(format!("Switch to {} to open this slot", key(c.mode)))
            }
            Some(c) => c,
            None => {
                if profile.mode == CareerMode::Career || checkpoint.is_some() {
                    return Err("Unowned legacy flight. Open in sandbox first".into());
                }
                snap.practice = true;
                notices.push("No profile in source. Flight opened in sandbox practice".into());
                profile.clone()
            }
        };
        career.sync_catalog(&self.catalog)?;
        if snap.practice && career.mode == CareerMode::Career {
            return Err("Practice flights cannot restore campaign progress".into());
        }
        let world = SimWorld::from_snapshot(self.catalog.clone(), snap)?;
        Ok(Ready {
            world,
            checkpoint,
            career,
            notices,
        })
    }

    fn install(&mut self, ready: Ready) {
        let Ready {
            world,
            checkpoint,
            career,
            notices,
        } = ready;
        self.map_cam = OrbitCamera::map_default(world.body().radius_m);
        self.target_orbit_alt_m = world.autopilot.target_orbit_alt_m;
        self.ui_settings.career_mode = career.mode == CareerMode::Career;
        self.career = career;
        self.world = Some(world);
        self.checkpoint = checkpoint;
        self.scene = AppScene::Flight;
        let paused = self.flight_paused;
        self.reset_flight_view();
        self.flight_paused = paused;
        self.session_ui.notice = notices.join(" · ");
        self.toast_message = self.load_summary();
    }

    pub(crate) fn load_summary(&self) -> String {
        if self.session_ui.notice.is_empty() {
            "Loaded".into()
        } else {
            self.session_ui.notice.clone()
        }
    }

    pub(crate) fn load_slot(&mut self, path: &Path) -> Result<(), String> {
        if self.demo.is_some() || self.tour_return.is_some() {
            return Err("Exit demo before loading".into());
        }
        let ready = self.prepare_slot(path, &self.career)?;
        self.install(ready);
        Ok(())
    }

    pub(crate) fn set_mode(&mut self, mode: CareerMode) -> Result<(), String> {
        self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
        if self.tour_return.is_some() || self.demo.is_some() {
            return Err("Exit demo first".into());
        }
        if self.career.mode == mode {
            return Ok(());
        }
        let mut next = Self::load_profile(&self.data_dir, Some(mode))?;
        next.sync_catalog(&self.catalog)?;
        let path = self.resume_path(mode);
        let incoming = if path.try_exists().map_err(|e| e.to_string())? {
            Some(self.prepare_slot(&path, &next)?)
        } else {
            None
        };
        if let Some(w) = &self.world {
            if !w.practice || self.career.mode == CareerMode::Sandbox {
                self.save_slot(&self.resume_path(self.career.mode))?;
            }
        }
        self.persist_profile()?;
        self.set_active(mode)?;
        self.quicksave_path = quick(&self.data_dir, mode);
        if let Some(mut loaded) = incoming {
            // Profile advances (such as research in the hangar) take precedence
            // over the copy in the suspended world. Manual F9 remains a rollback.
            loaded.career = next;
            self.install(loaded);
        } else {
            self.world = None;
            self.checkpoint = None;
            self.career = next;
            self.ui_settings.career_mode = mode == CareerMode::Career;
            self.scene = AppScene::Hangar;
            self.target_orbit_alt_m = 135000.;
            self.reset_flight_view();
        }
        self.session_ui.invalidate();
        Ok(())
    }

    pub(super) fn request_mode(&mut self, mode: CareerMode) {
        self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
        if mode == self.career.mode {
            return;
        }
        if self.world.is_some() {
            self.session_ui.switch = Some(mode);
        } else if let Err(e) = self.set_mode(mode) {
            self.toast_message = e;
        }
    }
}
