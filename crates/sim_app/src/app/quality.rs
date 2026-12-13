//! Display pacing and rendering cost are two independent measurements.
use super::{pause_settings::UiSettingsState, OrbitalSimApp};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Mode {
    #[default]
    Auto,
    Native,
    Balanced,
    Fast,
    #[serde(rename = "85")]
    Minimum,
}
impl Mode {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "native" => Ok(Self::Native),
            "balanced" => Ok(Self::Balanced),
            "fast" => Ok(Self::Fast),
            "85" => Ok(Self::Minimum),
            _ => Err("Use quality auto|native|balanced|fast|85".into()),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Native => "native",
            Self::Balanced => "balanced",
            Self::Fast => "fast",
            Self::Minimum => "85",
        }
    }
    pub fn level(self) -> u8 {
        match self {
            Self::Auto | Self::Native => 0,
            Self::Balanced => 2,
            Self::Fast => 4,
            Self::Minimum => 7,
        }
    }
}
impl UiSettingsState {
    fn validate(self) -> Result<Self, String> {
        if !matches!(self.msaa_samples, 2 | 4)
            || !(0.0..=1.5).contains(&self.bloom_scale)
            || !(0.0..=1.0).contains(&self.audio_volume)
            || !(30..=360).contains(&self.target_fps)
            || !(self.cap == 0 || (30..=360).contains(&self.cap))
        {
            return Err("Unsupported graphics or sound preferences".into());
        }
        Ok(self)
    }
    pub(super) fn load(root: &Path) -> Result<Self, String> {
        let path = root.join("saves/preferences.toml");
        match std::fs::read_to_string(path) {
            Ok(raw) => toml::from_str::<Self>(&raw)
                .map_err(|e| e.to_string())?
                .validate(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.to_string()),
        }
    }
    fn save(self, root: &Path) -> Result<(), String> {
        let dir = root.join("saves");
        let text = toml::to_string(&self.validate()?).map_err(|e| e.to_string())?;
        let temp = dir.join(format!(".preferences.{}.tmp", std::process::id()));
        std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(&temp, text))
            .and_then(|_| std::fs::rename(temp, dir.join("preferences.toml")))
            .map_err(|e| e.to_string())
    }
}
impl OrbitalSimApp {
    pub(super) fn persist_preferences(&mut self) {
        if self.demo.is_some() || self.tour_return.is_some() {
            return;
        }
        if let Err(e) = self.ui_settings.save(&self.data_dir) {
            self.toast_message = format!("Preferences could not be saved: {e}");
        }
    }
    pub(crate) fn set_quality(&mut self, name: &str) -> Result<String, String> {
        self.ui_settings.mode = Mode::from_name(name)?;
        self.perf.configure(&self.ui_settings, true);
        self.update_quality();
        self.persist_preferences();
        Ok(self.perf.report())
    }
    pub(super) fn quality_label(&self) -> String {
        let mut text = format!(
            "{} · L{} · {:.0}% · {} FPS · {}",
            self.ui_settings.mode.label(),
            self.perf.level,
            100. * self.perf.scale(),
            self.ui_settings.target_fps,
            self.perf.reason()
        );
        if let Some(p) = self
            .gl_renderer
            .lock()
            .ok()
            .and_then(|g| g.as_ref()?.last_passes.get())
        {
            text.push_str(&format!(
                "\n{}×{} · MSAA {}× · тени {} · SSAO {} · bloom {:.0}%",
                p.scene[0],
                p.scene[1],
                p.settings.msaa_samples,
                if p.settings.shadows_enabled {
                    "да"
                } else {
                    "нет"
                },
                if p.settings.ssao_enabled {
                    "да"
                } else {
                    "нет"
                },
                100. * p.settings.bloom_scale
            ));
        }
        text
    }
    pub(crate) fn display_state(&self) -> String {
        let s = &self.ui_settings;
        let actual = self
            .gl_renderer
            .lock()
            .ok()
            .and_then(|g| g.as_ref()?.last_passes.get());
        let last=actual.map(|p|{
            let g=p.settings;
            format!(r#"{{"frame":{},"scene":{:?},"viewport":{:?},"hdr":{},"msaa":{},"shadows":{},"ssao":{},"bloom":{},"scale":{}}}"#,
             p.frame,p.scene,p.viewport,p.hdr,g.msaa_samples,g.shadows_enabled,g.ssao_enabled,g.bloom_scale,g.render_scale)
        }).unwrap_or_else(||"null".into());
        format!(
            r#"{{"request":"{}","target_fps":{},"cap":{},"level":{},"scale":{},"reason":"{}","cost_us":{:.1},"audio_volume":{},"muted":{},"actual":{}}}"#,
            s.mode.label(),
            s.target_fps,
            s.cap,
            self.perf.level,
            self.perf.scale(),
            self.perf.reason(),
            self.perf.cost_us,
            s.audio_volume,
            s.audio_muted,
            last
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preferences_do_not_carry_financial_state() {
        let s = UiSettingsState {
            career_mode: true,
            audio_volume: 0.23,
            audio_muted: true,
            mode: Mode::Fast,
            cap: 60,
            ..Default::default()
        };
        let raw = toml::to_string(&s).unwrap();
        assert!(!raw.contains("career"));
        let restored: UiSettingsState = toml::from_str(&raw).unwrap();
        assert_eq!(
            restored,
            UiSettingsState {
                career_mode: false,
                ..s
            }
        );
        assert!(UiSettingsState { target_fps: 0, ..s }.validate().is_err());
    }
}
