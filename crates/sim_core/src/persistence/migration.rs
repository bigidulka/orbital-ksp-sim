//! Read-only upgrades. Neither a missing mod nor a successful migration writes to the slot.
use super::{validation::capacities, WorldSnapshot};
use crate::{CareerState, RuntimePart};
use sim_data::GameCatalog;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind,
    path::Path,
};

struct Migration<'a> {
    catalog: &'a GameCatalog,
    aliases: &'a BTreeMap<String, String>,
    notes: BTreeSet<String>,
}

impl Migration<'_> {
    /// Never change an ID which still resolves, follow chains or guess by display name.
    fn rename(&mut self, id: &mut String) -> Result<(), String> {
        if self.catalog.part(id).is_some() {
            return Ok(());
        }
        let Some(new) = self.aliases.get(id) else {
            return Ok(());
        };
        if self.catalog.part(new).is_none() {
            return Err(format!(
                "Missing part_id '{id}': mapped part '{new}' is not installed"
            ));
        }
        self.notes.insert(format!("Part ID: {id} -> {new}"));
        *id = new.clone();
        Ok(())
    }

    fn career(&mut self, c: &mut CareerState) -> Result<(), String> {
        for id in c.tech_tree.iter_mut().flat_map(|t| &mut t.part_ids).chain(
            c.contracts
                .iter_mut()
                .map(|t| &mut t.part)
                .filter(|id| !id.is_empty()),
        ) {
            self.rename(id)?;
        }
        Ok(())
    }

    fn parts(&mut self, parts: &mut [RuntimePart], v1: bool, suit: bool) -> Result<(), String> {
        for p in parts {
            self.rename(&mut p.part_id)?;
            if v1 && p.capacities_m3.is_empty() && !p.resources_m3.is_empty() {
                p.capacities_m3 = capacities(p, self.catalog, suit)?;
                self.notes.insert(format!("V1: restored missing tank capacities for '{}' from catalog. Saved quantities unchanged.",p.part_id));
            }
        }
        Ok(())
    }

    fn world(&mut self, s: &mut WorldSnapshot, scope: &str) -> Result<(), String> {
        let legacy = s.format_version == 1;
        if legacy {
            if s.fleet.is_none() {
                let node = if s.maneuver_burn_time_s.is_some() {
                    "one saved maneuver"
                } else {
                    "no saved maneuver"
                };
                self.notes.insert(format!("{scope} V1: active vessel only, {node}. No fleet, target vessel, crew roster, docking links, burn queue or structural timer. Crew initialized from cabin defaults."));
            }
            if s.career.is_none() {
                self.notes.insert(format!(
                    "{scope} V1: funds, science and career progress unavailable in this file."
                ));
            }
            if scope == "slot" && s.checkpoint.is_none() {
                self.notes.insert("V1: no saved launch checkpoint.".into());
            }
        }
        let suit = s
            .fleet
            .as_ref()
            .map_or(legacy && s.vessel.name == "EVA Astronaut (Jetpack)", |f| {
                f.runtime.eva_parent.is_some()
            });
        self.parts(&mut s.vessel.parts, legacy, suit)?;
        for d in &mut s.debris {
            self.parts(&mut d.parts, legacy, false)?;
        }
        if let Some(f) = &mut s.fleet {
            for tv in &mut f.background {
                self.parts(
                    &mut tv.vessel.parts,
                    legacy,
                    tv.runtime.eva_parent.is_some(),
                )?;
            }
        }
        if let Some(c) = &mut s.career {
            self.career(c)?;
        }
        if let Some(cp) = &mut s.checkpoint {
            if scope != "slot" {
                return Err("Nested launch checkpoint".into());
            }
            if let Some(before) = &mut cp.before {
                self.world(before, "before")?;
            }
            self.world(&mut cp.after, "after")?;
            self.career(&mut cp.career)?;
            for p in &mut cp.design.parts {
                self.rename(&mut p.part_id)?;
            }
        }
        Ok(())
    }
}

impl WorldSnapshot {
    /// Optional flat file at data/part_renames.toml, e.g. old_pod = "new_pod".
    pub fn load_part_renames(catalog: &GameCatalog) -> Result<BTreeMap<String, String>, String> {
        let path = catalog.data_root.join("part_renames.toml");
        match fs::read_to_string(&path) {
            Ok(text) => {
                toml::from_str(&text).map_err(|e| format!("Invalid {}: {e}", path.display()))
            }
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(err) => Err(format!("Cannot read {}: {err}", path.display())),
        }
    }

    /// The caller decides when to back up the original and persist the notices.
    pub fn load_for_catalog(
        path: &Path,
        catalog: &GameCatalog,
        renames: &BTreeMap<String, String>,
    ) -> Result<(Self, Vec<String>), String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read quicksave '{}': {e}", path.display()))?;
        let snap: Self = toml::from_str(&text)
            .map_err(|e| format!("Failed to parse WorldSnapshot TOML: {e}"))?;
        snap.prepare_for_catalog(catalog, renames)
    }

    /// Prepare a detached candidate. Failure drops the candidate without touching the live world.
    pub fn prepare_for_catalog(
        mut self,
        catalog: &GameCatalog,
        renames: &BTreeMap<String, String>,
    ) -> Result<(Self, Vec<String>), String> {
        let mut migration = Migration {
            catalog,
            aliases: renames,
            notes: BTreeSet::new(),
        };
        migration.world(&mut self, "slot")?;
        self.validate_catalog(catalog)?;
        self.vessel.mark_mass_dirty();
        Ok((self, migration.notes.into_iter().collect()))
    }
}
