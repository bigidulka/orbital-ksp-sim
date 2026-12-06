//! Declarative KSP-style Action Groups (`1..=10`, where key `0` maps to Group 10 / slot index `9`).
//!
//! Each vessel can carry an `ActionGroupBank` mapping 10 hotkey slots to zero or more
//! [`ActionKind`] commands, serializable to/from TOML blueprints and save snapshots.

use serde::{Deserialize, Serialize};

/// Discrete toggle/trigger actions assignable to KSP action groups (`1..9`, `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionKind {
    ToggleEngines,
    ToggleLandingLegs,
    ToggleSolarPanels,
    ToggleRcs,
    DeployParachutes,
    FireDecouplers,
    ToggleCrossfeed,
}

impl ActionKind {
    /// Human-readable UI label for the action.
    pub fn label(self) -> &'static str {
        match self {
            ActionKind::ToggleEngines => "Toggle Engines",
            ActionKind::ToggleLandingLegs => "Toggle Landing Legs",
            ActionKind::ToggleSolarPanels => "Toggle Solar Panels",
            ActionKind::ToggleRcs => "Toggle RCS",
            ActionKind::DeployParachutes => "Deploy Parachutes",
            ActionKind::FireDecouplers => "Fire Decouplers",
            ActionKind::ToggleCrossfeed => "Toggle Crossfeed",
        }
    }
}

/// Declarative binding pairing a 0-based group slot (`0..10`) with an [`ActionKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionGroupBinding {
    /// Slot index in `0..10` (`0..=8` = keys `1..=9`, `9` = key `0` / Group 10).
    pub slot: usize,
    pub action: ActionKind,
}

/// Bank of 10 KSP action groups indexed `0..10` (keys `1..=9`, `0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionGroupBank {
    /// 10 KSP action groups indexed `0..10` (keys `1..9`, `0`).
    pub groups: [Vec<ActionKind>; 10],
}

impl Default for ActionGroupBank {
    fn default() -> Self {
        Self::default_aerospace()
    }
}

impl ActionGroupBank {
    /// Empty bank with no bound actions in any of the 10 slots.
    pub fn empty() -> Self {
        Self {
            groups: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Sensible KSP aerospace defaults:
    /// - Group 1 (`1`): `ToggleSolarPanels`
    /// - Group 2 (`2`): `ToggleLandingLegs`
    /// - Group 3 (`3`): `ToggleRcs`
    /// - Group 4 (`4`): `ToggleEngines`
    /// - Group 5 (`5`): `DeployParachutes`
    /// - Group 6 (`6`): `ToggleCrossfeed`
    /// - Groups 7–10 (`7..9`, `0`): empty (user customizable)
    pub fn default_aerospace() -> Self {
        Self {
            groups: [
                vec![ActionKind::ToggleSolarPanels],
                vec![ActionKind::ToggleLandingLegs],
                vec![ActionKind::ToggleRcs],
                vec![ActionKind::ToggleEngines],
                vec![ActionKind::DeployParachutes],
                vec![ActionKind::ToggleCrossfeed],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ],
        }
    }

    /// Bind `action` to `slot` (`0..10`), avoiding duplicate entries in the same group.
    /// Out-of-range slots (`>= 10`) are safely ignored.
    pub fn bind(&mut self, slot: usize, action: ActionKind) {
        if let Some(group) = self.groups.get_mut(slot) {
            if !group.contains(&action) {
                group.push(action);
            }
        }
    }

    /// Remove `action` from `slot` (`0..10`) if present. Out-of-range slots are safely ignored.
    pub fn unbind(&mut self, slot: usize, action: ActionKind) {
        if let Some(group) = self.groups.get_mut(slot) {
            group.retain(|&a| a != action);
        }
    }

    /// Return the slice of actions bound to `slot` (`0..10`), or an empty slice if out of range.
    pub fn actions_for(&self, slot: usize) -> &[ActionKind] {
        self.groups.get(slot).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Human-readable label for a slot index (`0..10`), e.g. `"AG 1 [1]"` .. `"AG 10 [0]"`.
    pub fn slot_label(slot: usize) -> String {
        match slot {
            0..=8 => format!("AG {} [{}]", slot + 1, slot + 1),
            9 => "AG 10 [0]".to_string(),
            _ => format!("AG {}", slot + 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_aerospace_bindings_and_labels() {
        let bank = ActionGroupBank::default_aerospace();
        assert_eq!(bank.actions_for(0), &[ActionKind::ToggleSolarPanels]);
        assert_eq!(bank.actions_for(1), &[ActionKind::ToggleLandingLegs]);
        assert_eq!(bank.actions_for(2), &[ActionKind::ToggleRcs]);
        assert_eq!(bank.actions_for(3), &[ActionKind::ToggleEngines]);
        assert_eq!(bank.actions_for(4), &[ActionKind::DeployParachutes]);
        assert_eq!(bank.actions_for(5), &[ActionKind::ToggleCrossfeed]);
        for slot in 6..10 {
            assert!(bank.actions_for(slot).is_empty());
        }
        assert!(bank.actions_for(10).is_empty());

        assert_eq!(ActionGroupBank::slot_label(0), "AG 1 [1]");
        assert_eq!(ActionGroupBank::slot_label(8), "AG 9 [9]");
        assert_eq!(ActionGroupBank::slot_label(9), "AG 10 [0]");
    }

    #[test]
    fn bind_unbind_and_toml_serde_roundtrip() {
        let mut bank = ActionGroupBank::default_aerospace();

        // Bind new actions and verify idempotency (no duplicates)
        bank.bind(9, ActionKind::FireDecouplers);
        bank.bind(9, ActionKind::FireDecouplers);
        bank.bind(9, ActionKind::ToggleEngines);
        assert_eq!(
            bank.actions_for(9),
            &[ActionKind::FireDecouplers, ActionKind::ToggleEngines]
        );

        // Unbind existing action and verify out-of-range slots don't panic
        bank.unbind(9, ActionKind::FireDecouplers);
        bank.bind(99, ActionKind::ToggleRcs);
        bank.unbind(99, ActionKind::ToggleRcs);
        assert_eq!(bank.actions_for(9), &[ActionKind::ToggleEngines]);

        // TOML serialization roundtrip
        let toml_text = toml::to_string(&bank).expect("serialize ActionGroupBank to TOML");
        let parsed: ActionGroupBank =
            toml::from_str(&toml_text).expect("deserialize ActionGroupBank from TOML");
        assert_eq!(parsed, bank);

        // ActionGroupBinding roundtrip as well
        let binding = ActionGroupBinding {
            slot: 9,
            action: ActionKind::ToggleEngines,
        };
        let binding_toml = toml::to_string(&binding).expect("serialize ActionGroupBinding");
        let binding_parsed: ActionGroupBinding =
            toml::from_str(&binding_toml).expect("deserialize ActionGroupBinding");
        assert_eq!(binding_parsed, binding);
    }
}
