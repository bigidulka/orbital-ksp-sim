//! Career data and upgrade path, independent of in-flight simulation.
use super::{CareerState, Contract, Goal, TechNode};
use serde::Deserialize;
use sim_data::{GameCatalog, PartModule};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::OnceLock;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Definitions {
    pub tech_tree: Vec<TechNode>,
    pub contracts: Vec<Contract>,
}

pub(super) fn built_in() -> &'static Definitions {
    static DATA: OnceLock<Definitions> = OnceLock::new();
    DATA.get_or_init(|| {
        Definitions::parse(
            include_str!("../../../../data/career/tech_tree.toml"),
            include_str!("../../../../data/career/contracts.toml"),
        )
        .expect("bundled career definitions must be valid")
    })
}

impl Definitions {
    pub(super) fn parse(tech: &str, contracts: &str) -> Result<Self, String> {
        let data: Self = toml::from_str(&format!("{tech}\n{contracts}"))
            .map_err(|e| format!("Career TOML: {e}"))?;
        data.validate()?;
        Ok(data)
    }

    pub(super) fn read(dir: &Path) -> Result<Self, String> {
        if !dir.exists() {
            return Ok(built_in().clone());
        }
        let load = |name| {
            let path = dir.join(name);
            std::fs::read_to_string(&path)
                .map_err(|e| format!("Cannot read '{}': {e}", path.display()))
        };
        Self::parse(&load("tech_tree.toml")?, &load("contracts.toml")?)
    }

    fn validate(&self) -> Result<(), String> {
        if self.contracts.is_empty() || !self.tech_tree.iter().any(|n| n.tier == 0) {
            return Err("Career needs a starter tier and at least one mission".into());
        }
        let mut tech_ids = BTreeSet::new();
        let mut gated = BTreeSet::new();
        for n in &self.tech_tree {
            if n.id.trim().is_empty()
                || !tech_ids.insert(&n.id)
                || n.title.trim().is_empty()
                || n.part_ids.is_empty()
                || !n.cost_science.is_finite()
                || n.cost_science < 0.0
                || n.unlocked != (n.tier == 0)
                || (n.tier == 0) != n.requires.is_empty()
                || (n.tier == 0 && n.cost_science != 0.0)
            {
                return Err(format!("Invalid or duplicate research node '{}'", n.id));
            }
            // Every edge must decrease the tier. This also rules out all dependency cycles.
            for pre in &n.requires {
                if !self
                    .tech_tree
                    .iter()
                    .any(|p| p.id == *pre && p.tier < n.tier)
                {
                    return Err(format!(
                        "Research '{}' requires missing or non-earlier '{}'",
                        n.id, pre
                    ));
                }
            }
            for part in &n.part_ids {
                if part.trim().is_empty() || !gated.insert(part) {
                    return Err(format!("Invalid or repeated research part '{part}'"));
                }
            }
        }
        let mut missions = BTreeSet::new();
        for c in &self.contracts {
            let valid_threshold = match c.kind {
                Goal::Circular | Goal::Eclipse | Goal::Parachute => {
                    c.threshold > 0.0 && c.threshold <= 1.0
                }
                Goal::Mach | Goal::Orbit | Goal::Altitude | Goal::StageClimb | Goal::Rendezvous => {
                    c.threshold > 0.0 && c.threshold.is_finite()
                }
                Goal::Legacy => false,
                _ => c.threshold == 0.0,
            };
            if c.id.trim().is_empty()
                || !missions.insert(&c.id)
                || c.title.trim().is_empty()
                || c.description.trim().is_empty()
                || c.program.trim().is_empty()
                || c.bodies.is_empty()
                || c.completed
                || !valid_threshold
                || c.reward_funds < 0.0
                || !c.reward_funds.is_finite()
                || c.reward_science < 0.0
                || !c.reward_science.is_finite()
                || (c.kind == Goal::Report) != c.situation.is_some()
                || (c.kind == Goal::Report) == c.experiment.is_empty()
                || (c.kind == Goal::PartOrbit) == c.part.is_empty()
            {
                return Err(format!("Invalid or duplicate contract '{}'", c.id));
            }
        }
        Ok(())
    }

    pub(super) fn validate_references(&self, catalog: &GameCatalog) -> Result<(), String> {
        for node in &self.tech_tree {
            for id in &node.part_ids {
                if catalog.part(id).is_none() {
                    return Err(format!(
                        "Research '{}' requires missing part '{id}'",
                        node.id
                    ));
                }
            }
        }
        for c in &self.contracts {
            for id in &c.bodies {
                if catalog.body(id).is_none() {
                    return Err(format!(
                        "Contract '{}' references missing body '{id}'",
                        c.id
                    ));
                }
            }
            if c.kind == Goal::PartOrbit && catalog.part(&c.part).is_none() {
                return Err(format!(
                    "Contract '{}' refers to missing part '{}'",
                    c.id, c.part
                ));
            }
            if c.kind == Goal::Report && c.experiment != "crew_report" && !catalog.parts.values()
                .flat_map(|d| d.modules.iter())
                .any(|m| matches!(m, PartModule::Science { experiment_id, .. } if experiment_id == &c.experiment))
            {
                return Err(format!("Contract '{}' has unknown experiment '{}'",c.id,c.experiment));
            }
        }
        Ok(())
    }
}

impl CareerState {
    /// Apply the current definitions to an existing profile or a quicksave. Invalid
    /// definitions leave the previous profile completely untouched.
    pub fn sync_catalog(&mut self, catalog: &GameCatalog) -> Result<(), String> {
        let defs = Definitions::read(&catalog.data_root.join("career"))?;
        defs.validate_references(catalog)?;
        self.reconcile(defs);
        Ok(())
    }

    pub(super) fn reconcile(&mut self, mut defs: Definitions) {
        for c in &mut defs.contracts {
            c.completed = self
                .contracts
                .iter()
                .any(|old| old.completed && old.id == c.id);
        }
        // Old saves had a single node per tier. Splitting a purchased tier must never
        // relock its parts. Later versions apply purchases by stable node ID only.
        let legacy_tiers =
            !self.tech_tree.is_empty() && self.tech_tree.iter().all(|n| n.requires.is_empty());
        for n in &mut defs.tech_tree {
            n.unlocked |= self.tech_tree.iter().any(|old| {
                old.unlocked && (n.id == old.id || (legacy_tiers && n.tier == old.tier))
            });
        }
        self.contracts = defs.contracts;
        self.tech_tree = defs.tech_tree;
    }
}
