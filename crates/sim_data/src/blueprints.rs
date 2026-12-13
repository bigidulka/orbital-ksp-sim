//! User designs share the preset TOML schema, never the preset namespace.
use crate::{CatalogError, GameCatalog, VesselBlueprint};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn next_id() -> String {
    // Ensure distinct IDs even on systems with a coarse clock. The no-clobber
    // publish below also protects against collisions with other processes.
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let previous = LAST
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |last| {
            Some(now.max(last + 1))
        })
        .unwrap();
    format!("bp_{:016x}", now.max(previous + 1))
}

fn valid_id(id: &str) -> bool {
    id.strip_prefix("bp_").is_some_and(|s| {
        s.len() == 16
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}

fn io_error(path: &Path, source: io::Error) -> CatalogError {
    CatalogError::Io {
        path: path.to_owned(),
        source,
    }
}

fn atomic_write(
    path: &Path,
    replace: bool,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    let dir = path.parent().expect("blueprint is inside a directory");
    fs::create_dir_all(dir)?;
    let temp = dir.join(format!(".{}-{}.tmp", std::process::id(), next_id()));
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    let result: io::Result<()> = (|| {
        write(&mut out)?;
        out.sync_all()?;
        drop(out);
        if replace {
            fs::rename(&temp, path)?;
        } else {
            // Publish a fully synced file only if no other process owns this ID.
            fs::hard_link(&temp, path)?;
        }
        Ok(())
    })();
    let _ = fs::remove_file(&temp);
    result?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

impl GameCatalog {
    fn blueprint_dir(&self) -> PathBuf {
        self.data_root.join("saves/blueprints")
    }

    fn blueprint_path(&self, id: &str) -> Result<PathBuf, CatalogError> {
        if !valid_id(id) {
            return Err(CatalogError::Validation("Invalid user blueprint ID".into()));
        }
        Ok(self.blueprint_dir().join(format!("{id}.toml")))
    }

    /// Newest first. A broken or mod-dependent design cannot block catalog startup.
    pub fn user_blueprint_ids(&self) -> Result<Vec<String>, CatalogError> {
        let dir = self.blueprint_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(io_error(&dir, e)),
        };
        let mut ids = Vec::new();
        for entry in entries {
            let name = entry.map_err(|e| io_error(&dir, e))?.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|n| n.strip_suffix(".toml"))
                .filter(|id| valid_id(id))
            {
                ids.push(id.to_owned());
            }
        }
        ids.sort_unstable_by(|a, b| b.cmp(a));
        Ok(ids)
    }

    pub fn load_user_blueprint(&self, id: &str) -> Result<VesselBlueprint, CatalogError> {
        let path = self.blueprint_path(id)?;
        let metadata = fs::symlink_metadata(&path).map_err(|e| io_error(&path, e))?;
        if !metadata.is_file() {
            return Err(CatalogError::Validation(
                "Expected a regular blueprint file".into(),
            ));
        }
        let vessel = crate::catalog::parse_toml_file(&path)?;
        self.validate_vessel(&vessel)?;
        Ok(vessel)
    }

    /// Only an explicit user ID permits replacement. Names never become paths.
    pub fn save_user_blueprint(
        &self,
        replace_id: Option<&str>,
        vessel: &VesselBlueprint,
    ) -> Result<String, CatalogError> {
        if vessel.name.trim().is_empty() || vessel.name.chars().any(char::is_control) {
            return Err(CatalogError::Validation(
                "Enter a non-empty single-line vessel name".into(),
            ));
        }
        self.validate_vessel(vessel)?;
        let id = match replace_id {
            Some(id) => {
                // Refuse to overwrite a missing, damaged or externally renamed file.
                if self.load_user_blueprint(id)?.name != vessel.name {
                    return Err(CatalogError::Validation(
                        "Blueprint name changed. Use Save As.".into(),
                    ));
                }
                id.to_owned()
            }
            None => next_id(),
        };
        let path = self.blueprint_path(&id)?;
        let text = vessel.to_toml_string().map_err(|e| {
            CatalogError::Validation(format!("Failed to serialize vessel '{}': {e}", vessel.name))
        })?;
        atomic_write(&path, replace_id.is_some(), |out| {
            out.write_all(text.as_bytes())
        })
        .map_err(|e| io_error(&path, e))?;
        Ok(id)
    }

    /// Legacy callers can still export a copy. Old slugs never authorize overwrites.
    pub fn save_vessel_blueprint(
        &self,
        _slug: &str,
        vessel: &VesselBlueprint,
    ) -> Result<PathBuf, CatalogError> {
        self.blueprint_path(&self.save_user_blueprint(None, vessel)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blueprint_interrupted_replace_and_collision_leave_last_copy_intact() {
        let root = std::env::var_os("ORBITAL_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("sim-data-{}-{}", std::process::id(), next_id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("design.toml");
        atomic_write(&path, false, |out| out.write_all(b"old")).unwrap();
        let error = atomic_write(&path, true, |out| {
            out.write_all(b"partially serialized")?;
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "simulated interrupted write",
            ))
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(fs::read(&path).unwrap(), b"old");
        let collision = atomic_write(&path, false, |out| out.write_all(b"collision")).unwrap_err();
        assert_eq!(collision.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        atomic_write(&path, true, |out| out.write_all(b"new")).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new");
        fs::remove_dir_all(dir).unwrap();
    }
}
