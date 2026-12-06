//! Zero-asset procedural mathematical DSP audio engine for orbital rocket flight.
//!
//! All sound is synthesized in real time from physical flight telemetry and discrete
//! one-shot events — zero external audio assets, zero allocations in the audio callback,
//! and graceful headless fallback if no audio output device is available.

pub mod backend;
pub mod synth;

pub use backend::AudioEngine;
pub use synth::RocketSynth;

/// Continuous flight and UI state driving the procedural audio synthesizer.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioTelemetry {
    /// Commanded throttle position in `0.0..=1.0`.
    pub throttle: f32,
    /// Normalized active engine thrust (`total_active_thrust / max_thrust`) in `0.0..=1.0`.
    pub thrust_fraction: f32,
    /// Normalized atmospheric density (`0.0` in vacuum .. `1.0` at sea level).
    /// Controls real space acoustics: external sound attenuates and low-passes cleanly
    /// as the vehicle leaves the atmosphere, leaving only muffled hull-conducted rumble.
    pub atmo_density_norm: f32,
    /// Normalized aerodynamic dynamic pressure (peaks at Max-Q) in `0.0..=1.0`.
    pub dynamic_pressure_norm: f32,
    /// Current Mach number (drives transonic buffet and Mach 1.0 shock thump).
    pub mach: f32,
    /// Normalized aerothermal heating / reentry plasma intensity in `0.0..=1.0`.
    pub heat_norm: f32,
    /// Normalized RCS cold-gas thruster activity in `0.0..=1.0`.
    pub rcs_active: f32,
    /// Simulation pause flag (mutes flight roar while keeping UI feedback alive).
    pub paused: bool,
    /// Whether the player is in the Vehicle Assembly Building / hangar.
    pub in_hangar: bool,
    /// Master output gain in `0.0..=1.0`.
    pub master_volume: f32,
    /// Hard mute switch.
    pub muted: bool,
}

/// Discrete one-shot procedural audio events triggered by simulation or UI actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundEvent {
    /// Metallic pyrotechnic decoupler clank + pneumatic separation burst.
    StageSeparate,
    /// Low-end engine ignition sub-thump + crackle transient.
    EngineIgnition,
    /// Chugging turbopump sputter fade-down on propellant exhaustion.
    EngineFlameout,
    /// Crisp mechanical click / ratchet when snapping a part in the VAB.
    AttachPart,
    /// Lower mechanical release click when detaching a part in the VAB.
    DetachPart,
    /// Clean subtle cockpit switch tick for UI interaction.
    UiClick,
    /// Warm harmonic C-E-G-B synth chime chord on achieving stable orbit.
    OrbitAchieved,
    /// Dual-pulse master caution cockpit warning beep.
    WarningBeep,
    /// Multi-layer procedural rocket crash / part detonation explosion.
    Explosion,
    /// Hydrodynamic water splashdown thump and foaming spray rush.
    Splashdown,
    /// Aerospace hydraulic landing gear actuator whirr + end-stop mechanical lock clunk.
    LandingGear,
}

impl SoundEvent {
    /// Encodes an event as a compact non-zero `u8` tag for lock-free ring buffers.
    #[inline]
    pub(crate) const fn to_tag(self) -> u8 {
        match self {
            SoundEvent::StageSeparate => 1,
            SoundEvent::EngineIgnition => 2,
            SoundEvent::EngineFlameout => 3,
            SoundEvent::AttachPart => 4,
            SoundEvent::DetachPart => 5,
            SoundEvent::UiClick => 6,
            SoundEvent::OrbitAchieved => 7,
            SoundEvent::WarningBeep => 8,
            SoundEvent::Explosion => 9,
            SoundEvent::Splashdown => 10,
            SoundEvent::LandingGear => 11,
        }
    }

    /// Decodes a non-zero `u8` tag back into a [`SoundEvent`].
    #[inline]
    pub(crate) const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(SoundEvent::StageSeparate),
            2 => Some(SoundEvent::EngineIgnition),
            3 => Some(SoundEvent::EngineFlameout),
            4 => Some(SoundEvent::AttachPart),
            5 => Some(SoundEvent::DetachPart),
            6 => Some(SoundEvent::UiClick),
            7 => Some(SoundEvent::OrbitAchieved),
            8 => Some(SoundEvent::WarningBeep),
            9 => Some(SoundEvent::Explosion),
            10 => Some(SoundEvent::Splashdown),
            11 => Some(SoundEvent::LandingGear),
            _ => None,
        }
    }
}
