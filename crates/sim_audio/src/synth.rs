//! Pure deterministic mathematical DSP synthesis engine.
//!
//! Zero heap allocations, zero locks, and zero external assets: every sample is
//! computed in real time from physical flight telemetry and procedural one-shot voices.

use std::f32::consts::{FRAC_1_PI, PI, TAU};

use crate::{AudioTelemetry, SoundEvent};

const MAX_VOICES: usize = 16;
/// Control-rate decimation block size (32 samples @ 48 kHz = 1.5 kHz control update rate).
const CTRL_BLOCK_SIZE: u32 = 32;

/// Fast Padé approximant for `tanh(x)` clamped cleanly to `[-1.0, 1.0]` for `|x| > 3.0`.
#[inline]
fn fast_tanh(x: f32) -> f32 {
    if x >= 3.0 {
        1.0
    } else if x <= -3.0 {
        -1.0
    } else {
        let x2 = x * x;
        x * (27.0 + x2) / (27.0 + 9.0 * x2)
    }
}

/// Compute one-pole smoothing alpha for cutoff frequency `cutoff_hz` at `sample_rate`.
#[inline]
fn one_pole_alpha(cutoff_hz: f32, sample_rate: f32) -> f32 {
    let fc = cutoff_hz.clamp(5.0, sample_rate * 0.45);
    1.0 - (-TAU * fc / sample_rate).exp()
}

/// Compute Chamberlin SVF `(f, damp)` coefficients for `(cutoff_hz, q)` at `sample_rate`.
#[inline]
fn svf_coeffs(cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32) {
    let fc = cutoff_hz.clamp(18.0, sample_rate * 0.30);
    let f = (2.0 * (PI * fc / sample_rate).sin()).min(0.85);
    let damp = (1.0 / q.max(0.55)).clamp(0.08, 1.8);
    (f, damp)
}

/// Fast deterministic 64-bit xorshift PRNG (zero allocations, audio-callback safe).
#[derive(Debug, Clone)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform white noise in `[-1.0, 1.0]`.
    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        // Upper 24 bits mapped cleanly to [-1, 1]
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (2.0 / 16_777_215.0) - 1.0
    }

    /// Uniform value in `[0.0, 1.0]`.
    #[inline]
    fn next_unipolar(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_215.0)
    }
}

/// Paul Kellet 7-pole pink noise filter (-3 dB/octave spectral slope).
#[derive(Debug, Clone, Default)]
struct PinkFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    b4: f32,
    b5: f32,
    b6: f32,
}

impl PinkFilter {
    #[inline]
    fn process(&mut self, white: f32) -> f32 {
        self.b0 = 0.99886 * self.b0 + white * 0.0555179;
        self.b1 = 0.99332 * self.b1 + white * 0.0750759;
        self.b2 = 0.96900 * self.b2 + white * 0.153_852;
        self.b3 = 0.86650 * self.b3 + white * 0.3104856;
        self.b4 = 0.55000 * self.b4 + white * 0.5329522;
        self.b5 = -0.7616 * self.b5 - white * 0.0168980;
        let pink = self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362;
        self.b6 = white * 0.115926;
        pink * 0.11
    }
}

/// Simple one-pole IIR filter (low-pass / high-pass).
#[derive(Debug, Clone, Default)]
struct OnePole {
    z1: f32,
}

impl OnePole {
    #[inline]
    fn lowpass_alpha(&mut self, input: f32, alpha: f32) -> f32 {
        self.z1 += alpha * (input - self.z1);
        self.z1
    }

    #[inline]
    fn highpass_alpha(&mut self, input: f32, alpha: f32) -> f32 {
        input - self.lowpass_alpha(input, alpha)
    }

    #[inline]
    fn lowpass(&mut self, input: f32, cutoff_hz: f32, sample_rate: f32) -> f32 {
        let alpha = one_pole_alpha(cutoff_hz, sample_rate);
        self.lowpass_alpha(input, alpha)
    }

    #[inline]
    fn highpass(&mut self, input: f32, cutoff_hz: f32, sample_rate: f32) -> f32 {
        input - self.lowpass(input, cutoff_hz, sample_rate)
    }
}

/// Chamberlin State-Variable Filter (simultaneous LP / BP / HP with resonance).
///
/// Frequency is clamped safely below Nyquist/3 to guarantee unconditional stability.
#[derive(Debug, Clone, Default)]
struct SvFilter {
    low: f32,
    band: f32,
}

impl SvFilter {
    /// Process one sample using precomputed `(f, damp)` coefficients.
    #[inline]
    fn process_coeffs(&mut self, input: f32, f: f32, damp: f32) -> (f32, f32, f32) {
        let high = input - self.low - damp * self.band;
        self.band += f * high;
        self.low += f * self.band;

        // Soft guard against denormals / runaway
        if !self.low.is_finite() || !self.band.is_finite() {
            self.low = 0.0;
            self.band = 0.0;
            return (0.0, 0.0, 0.0);
        }

        (self.low, self.band, high)
    }

    /// Returns `(lowpass, bandpass, highpass)`.
    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32) {
        let (f, damp) = svf_coeffs(cutoff_hz, q, sample_rate);
        self.process_coeffs(input, f, damp)
    }
}

/// Active procedural one-shot voice.
#[derive(Debug, Clone)]
enum VoiceKind {
    /// Metallic decoupler pyrotechnic clang + pneumatic separation burst.
    StageSeparate {
        t: f32,
        dur: f32,
        p1: f32,
        p2: f32,
        p3: f32,
        bp: SvFilter,
        lp: OnePole,
    },
    /// Low-end engine ignition sub-thump (110 -> 32 Hz) + shock crackle burst.
    EngineIgnition {
        t: f32,
        dur: f32,
        phase: f32,
        bp: SvFilter,
        lp: OnePole,
    },
    /// Chugging turbopump sputter fade-down on flameout.
    EngineFlameout {
        t: f32,
        dur: f32,
        chug_phase: f32,
        whine_phase: f32,
        lp: OnePole,
    },
    /// Crisp VAB mechanical ratchet click (`attach = true`) or lower release (`false`).
    PartClick {
        t: f32,
        dur: f32,
        attach: bool,
        p1: f32,
        p2: f32,
        bp: SvFilter,
    },
    /// Clean cockpit UI switch tick.
    UiClick {
        t: f32,
        dur: f32,
        phase: f32,
    },
    /// Warm harmonic Cmaj7 (C-E-G-B) arpeggiated chime chord on orbit insertion.
    OrbitAchieved {
        t: f32,
        dur: f32,
        phases: [f32; 4],
        shimmer_phase: f32,
    },
    /// Dual-pulse cockpit master caution beep.
    WarningBeep {
        t: f32,
        dur: f32,
        phase: f32,
    },
    /// Subtle transonic Mach 1.0 shock thump triggered automatically on crossing Mach 1.
    MachThump {
        t: f32,
        dur: f32,
        phase: f32,
        lp: OnePole,
    },
    /// Visceral multi-layer procedural rocket crash / part detonation explosion.
    ///
    /// - Instant broadband pressure-crack transient (`0..35 ms`)
    /// - Sub-bass shockwave boom (`115 Hz -> 26 Hz` over `0.95 s`) with soft tanh saturation
    /// - Filtered roaring fireball rumble (brown/pink noise, low-pass `1800 Hz -> 160 Hz` over `1.6 s`)
    /// - Metallic shrapnel crackle bursts (sparse high-passed impulses `0.05..0.75 s`)
    Explosion {
        t: f32,
        dur: f32,
        sub_phase: f32,
        brown: f32,
        pink: PinkFilter,
        fire_lp: OnePole,
        shrapnel_hp: OnePole,
        shrapnel_bp: SvFilter,
        shrapnel_env: f32,
        crack_hp: OnePole,
        hull_lp: OnePole,
    },
    /// Procedural hydrodynamic water splashdown:
    /// soft low-end hull thump (`95 Hz -> 42 Hz`, `0.25 s`) + foaming bandpass/highpass
    /// water spray rush (`0.02..1.35 s`) with bubbly amplitude modulation.
    Splashdown {
        t: f32,
        dur: f32,
        thump_phase: f32,
        bubble_p1: f32,
        bubble_p2: f32,
        spray_bp: SvFilter,
        spray_hp: OnePole,
        foam_lp: OnePole,
    },
    /// Crisp aerospace hydraulic landing gear actuator whirr (`220 -> 340 Hz`)
    /// + mechanical end-stop lock clunk (`0.42 s`).
    LandingGear {
        t: f32,
        dur: f32,
        motor_phase: f32,
        harm_phase: f32,
        latch_p1: f32,
        latch_p2: f32,
        whirr_bp: SvFilter,
        latch_bp: SvFilter,
    },
}

impl VoiceKind {
    fn is_done(&self) -> bool {
        match self {
            VoiceKind::StageSeparate { t, dur, .. }
            | VoiceKind::EngineIgnition { t, dur, .. }
            | VoiceKind::EngineFlameout { t, dur, .. }
            | VoiceKind::PartClick { t, dur, .. }
            | VoiceKind::UiClick { t, dur, .. }
            | VoiceKind::OrbitAchieved { t, dur, .. }
            | VoiceKind::WarningBeep { t, dur, .. }
            | VoiceKind::MachThump { t, dur, .. }
            | VoiceKind::Explosion { t, dur, .. }
            | VoiceKind::Splashdown { t, dur, .. }
            | VoiceKind::LandingGear { t, dur, .. } => *t >= *dur,
        }
    }

    fn age(&self) -> f32 {
        match self {
            VoiceKind::StageSeparate { t, .. }
            | VoiceKind::EngineIgnition { t, .. }
            | VoiceKind::EngineFlameout { t, .. }
            | VoiceKind::PartClick { t, .. }
            | VoiceKind::UiClick { t, .. }
            | VoiceKind::OrbitAchieved { t, .. }
            | VoiceKind::WarningBeep { t, .. }
            | VoiceKind::MachThump { t, .. }
            | VoiceKind::Explosion { t, .. }
            | VoiceKind::Splashdown { t, .. }
            | VoiceKind::LandingGear { t, .. } => *t,
        }
    }

    /// Whether this voice represents a UI / non-atmosphere-attenuated sound.
    fn is_ui_or_cockpit(&self) -> bool {
        matches!(
            self,
            VoiceKind::PartClick { .. }
                | VoiceKind::UiClick { .. }
                | VoiceKind::OrbitAchieved { .. }
                | VoiceKind::WarningBeep { .. }
        )
    }

    /// Whether this voice handles its own internal vacuum/atmosphere acoustic shaping.
    fn has_custom_atmo_acoustics(&self) -> bool {
        matches!(self, VoiceKind::Explosion { .. })
    }

    fn next_sample(&mut self, dt: f32, sr: f32, atmo_density: f32, rng: &mut XorShift64) -> f32 {
        match self {
            VoiceKind::StageSeparate {
                t,
                dur,
                p1,
                p2,
                p3,
                bp,
                lp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                let white = rng.next_bipolar();

                // Inharmonic FM metallic pyrotechnic bolt clang
                let f1 = 420.0;
                let f2 = 687.0;
                let f3 = 1193.0;
                *p1 = (*p1 + TAU * f1 * dt) % TAU;
                *p2 = (*p2 + TAU * f2 * dt) % TAU;
                *p3 = (*p3 + TAU * f3 * dt) % TAU;

                let metal_env = (-time * 16.0).exp();
                let fm = (*p1 + 2.4 * metal_env * p2.sin()).sin() * 0.55
                    + p3.sin() * 0.30 * (-time * 24.0).exp();
                let metal = fm * metal_env * 0.55;

                // Initial pyrotechnic thump (first 60 ms)
                let thump_env = (-time * 32.0).exp();
                let thump = lp.lowpass(white, 130.0, sr) * thump_env * 2.4;

                // Pneumatic spring/gas push-off hiss
                let hiss_attack = (time / 0.008).min(1.0);
                let hiss_env = hiss_attack * (-time * 5.2).exp();
                let (_, hiss_bp, _) = bp.process(white, 1650.0, 1.4, sr);
                let hiss = hiss_bp * hiss_env * 0.55;

                metal + thump + hiss
            }
            VoiceKind::EngineIgnition {
                t,
                dur,
                phase,
                bp,
                lp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                let white = rng.next_bipolar();

                // Pitch-swept sub-bass ignition thump: 110 Hz -> 32 Hz
                let sweep = (-time * 7.5).exp();
                let freq = 32.0 + 78.0 * sweep;
                *phase = (*phase + TAU * freq * dt) % TAU;
                let attack = (time / 0.006).min(1.0);
                let sub_env = attack * (-time * 4.2).exp();
                let sub = phase.sin() * sub_env * 0.80;

                // Pressurized combustion shock crackle
                let crack_env = (time / 0.012).min(1.0) * (-time * 6.5).exp();
                let burst_gate = if rng.next_unipolar() > 0.72 { 1.6 } else { 0.45 };
                let (_, crack_bp, _) = bp.process(white * burst_gate, 520.0 + 380.0 * sweep, 1.8, sr);
                let rumble = lp.lowpass(white, 140.0, sr) * crack_env * 1.5;

                sub + crack_bp * crack_env * 0.55 + rumble * 0.5
            }
            VoiceKind::EngineFlameout {
                t,
                dur,
                chug_phase,
                whine_phase,
                lp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                let progress = (time / *dur).clamp(0.0, 1.0);
                let env = (1.0 - progress).powf(1.5);

                // Sputtering chug rate slows down from 18 Hz -> 5 Hz
                let chug_hz = 18.0 - 13.0 * progress;
                *chug_phase = (*chug_phase + TAU * chug_hz * dt) % TAU;
                let chug_gate = (0.5 + 0.5 * chug_phase.sin()).powf(2.2);

                // Turbopump spindown whine 780 Hz -> 140 Hz
                let whine_hz = 140.0 + 640.0 * (1.0 - progress).powf(2.0);
                *whine_phase = (*whine_phase + TAU * whine_hz * dt) % TAU;

                let noise = lp.lowpass(rng.next_bipolar(), 220.0 + 260.0 * (1.0 - progress), sr);
                let chug = noise * chug_gate * env * 1.6;
                let whine = whine_phase.sin() * env * 0.14;
                chug + whine
            }
            VoiceKind::PartClick {
                t,
                dur,
                attach,
                p1,
                p2,
                bp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                let white = rng.next_bipolar();
                if *attach {
                    // Crisp two-stage mechanical snap / ratchet click
                    let f1 = 1420.0;
                    let f2 = 2680.0;
                    *p1 = (*p1 + TAU * f1 * dt) % TAU;
                    *p2 = (*p2 + TAU * f2 * dt) % TAU;

                    let click1 = (-time * 95.0).exp();
                    let t2 = (time - 0.022).max(0.0);
                    let click2 = if time >= 0.022 {
                        (-t2 * 115.0).exp() * 0.85
                    } else {
                        0.0
                    };
                    let (_, n_bp, _) = bp.process(white, 2400.0, 2.2, sr);
                    (p1.sin() * 0.35 + p2.sin() * 0.25 + n_bp * 0.5) * (click1 + click2) * 0.45
                } else {
                    // Lower mechanical release clunk
                    let f1 = 560.0;
                    let f2 = 980.0;
                    *p1 = (*p1 + TAU * f1 * dt) % TAU;
                    *p2 = (*p2 + TAU * f2 * dt) % TAU;

                    let env = (-time * 55.0).exp();
                    let (_, n_bp, _) = bp.process(white, 920.0, 1.8, sr);
                    (p1.sin() * 0.45 + p2.sin() * 0.20 + n_bp * 0.45) * env * 0.42
                }
            }
            VoiceKind::UiClick { t, dur, phase } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                // Short, clean cockpit toggle switch transient
                let freq = 1850.0 - 650.0 * (time / *dur);
                *phase = (*phase + TAU * freq * dt) % TAU;
                let env = (time / 0.0015).min(1.0) * (-time * 140.0).exp();
                phase.sin() * env * 0.28
            }
            VoiceKind::OrbitAchieved {
                t,
                dur,
                phases,
                shimmer_phase,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                // Warm Cmaj7 chord: C4, E4, G4, B4 with gentle staggered arpeggio entry
                const NOTES: [f32; 4] = [261.6256, 329.6276, 391.9954, 493.8833];
                const ONSETS: [f32; 4] = [0.0, 0.11, 0.22, 0.34];

                // Subtle shimmer LFO for lush synth pad warmth
                *shimmer_phase = (*shimmer_phase + TAU * 3.8 * dt) % TAU;
                let lfo = 1.0 + 0.06 * shimmer_phase.sin();

                let mut sum = 0.0;
                for i in 0..4 {
                    let note_t = time - ONSETS[i];
                    if note_t <= 0.0 {
                        continue;
                    }
                    phases[i] = (phases[i] + TAU * NOTES[i] * dt) % TAU;
                    // Smooth ADSR: 45 ms attack, warm exponential sustain/release
                    let attack = (note_t / 0.045).min(1.0);
                    let tail_fade = ((dur.max(0.01) - time) / 0.65).clamp(0.0, 1.0);
                    let decay = (-note_t * 0.95).exp() * 0.72 + 0.28 * tail_fade;
                    let env = attack * decay * tail_fade;

                    // Fundamental + gentle 2nd harmonic bell warmth
                    let p = phases[i];
                    let tone = p.sin() * 0.78 + (2.0 * p).sin() * 0.16 * (-note_t * 2.5).exp();
                    sum += tone * env;
                }
                sum * 0.24 * lfo
            }
            VoiceKind::WarningBeep { t, dur, phase } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                // Classic cockpit double-beep: 880 Hz (0..95 ms) + 660 Hz (135..230 ms)
                let (active, freq, local_t, seg_dur) = if time < 0.095 {
                    (true, 880.0, time, 0.095)
                } else if (0.135..0.230).contains(&time) {
                    (true, 660.0, time - 0.135, 0.095)
                } else {
                    (false, 880.0, 0.0, 0.095)
                };
                if !active {
                    return 0.0;
                }
                *phase = (*phase + TAU * freq * dt) % TAU;
                let fade_in = (local_t / 0.005).min(1.0);
                let fade_out = ((seg_dur - local_t) / 0.008).clamp(0.0, 1.0);
                let env = fade_in * fade_out;
                // Slightly brassy square-tinted sine for crisp cockpit readability
                let s = phase.sin();
                (s * 0.8 + (3.0 * *phase).sin() * 0.14) * env * 0.30
            }
            VoiceKind::MachThump { t, dur, phase, lp } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }
                let freq = 28.0 + 62.0 * (-time * 9.0).exp();
                *phase = (*phase + TAU * freq * dt) % TAU;
                let env = (time / 0.015).min(1.0) * (-time * 5.0).exp();
                let thump = phase.sin() * env * 0.65;
                let puff = lp.lowpass(rng.next_bipolar(), 180.0, sr) * env * 0.85;
                thump + puff
            }
            VoiceKind::Explosion {
                t,
                dur,
                sub_phase,
                brown,
                pink,
                fire_lp,
                shrapnel_hp,
                shrapnel_bp,
                shrapnel_env,
                crack_hp,
                hull_lp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }

                let white = rng.next_bipolar();
                let pink_s = pink.process(white);
                *brown = (*brown * 0.986 + white * 0.145).clamp(-1.5, 1.5);

                // Smooth end-of-voice fade to guarantee click-free decay to exact silence
                let tail_fade = ((*dur - time) / 0.12).clamp(0.0, 1.0);

                // 1. Instant broadband pressure-crack transient (0..35 ms)
                let crack = if time < 0.035 {
                    let attack = (time / 0.0012).min(1.0);
                    let decay = (-time * 105.0).exp();
                    let snap = crack_hp.highpass(white, 950.0, sr);
                    (white * 0.45 + snap * 0.95) * attack * decay * 1.15
                } else {
                    0.0
                };

                // 2. Massive sub-bass shockwave boom: 115 Hz -> 26 Hz over 0.95 s, soft tanh saturation
                let sub_u = (time / 0.95).clamp(0.0, 1.0);
                let sub_freq = 26.0 + 89.0 * (1.0 - sub_u).powf(2.2);
                *sub_phase = (*sub_phase + TAU * sub_freq * dt) % TAU;
                let sub_env = if time < 0.95 {
                    let attack = (time / 0.004).min(1.0);
                    let decay = (-time * 3.1).exp() * (1.0 - sub_u).powf(0.45);
                    attack * decay
                } else {
                    0.0
                };
                let sub_raw = (sub_phase.sin() + 0.25 * (2.0 * *sub_phase).sin() * (1.0 - sub_u))
                    * sub_env
                    * 1.65;
                let sub_boom = sub_raw.tanh() * 0.85;

                // 3. Deep filtered roaring fireball rumble: brown/pink noise through time-varying
                //    lowpass 1800 Hz -> 160 Hz over 1.6 s
                let fire_u = (time / 1.6).clamp(0.0, 1.0);
                let fire_cutoff = 160.0 + 1640.0 * (1.0 - fire_u).powf(2.0);
                let fire_src = *brown * 0.95 + pink_s * 1.15;
                let fire_filtered = fire_lp.lowpass(fire_src, fire_cutoff, sr);
                let fire_attack = (time / 0.015).min(1.0);
                let fire_env = fire_attack * (-time * 1.95).exp() * tail_fade;
                let fireball = fire_filtered * fire_env * 1.15;

                // 4. Metallic shrapnel crackle bursts: sparse high-passed impulses in 0.05..0.75 s
                if (0.05..=0.75).contains(&time) {
                    let shrap_u = (time - 0.05) / 0.70;
                    // Sparse density tapers down over the burst window
                    let trigger_thresh = 0.9965 + 0.0022 * shrap_u;
                    if rng.next_unipolar() > trigger_thresh {
                        let amp = (0.55 + 0.65 * rng.next_unipolar()) * (1.0 - 0.65 * shrap_u);
                        *shrapnel_env = (*shrapnel_env + amp).min(1.5);
                    }
                }
                *shrapnel_env *= (-dt * 75.0).exp();
                let shrap_hp_sig = shrapnel_hp.highpass(white, 2400.0, sr);
                let (_, shrap_bp_sig, _) = shrapnel_bp.process(shrap_hp_sig, 3800.0, 2.4, sr);
                let shrapnel = (shrap_hp_sig * 0.45 + shrap_bp_sig * 0.85) * *shrapnel_env * 0.75;

                // Vacuum acoustics consistency:
                // Full atmosphere: broadband crack + sub boom + roaring fireball + metallic shrapnel.
                // Vacuum (atmo_density < 0.05): strongly attenuate airborne crackle/shrapnel/highs
                // and preserve low muffled hull-conducted shockwave thud (KSP / The Expanse feel).
                let atmo = atmo_density.clamp(0.0, 1.0);
                let air_scale = if atmo < 0.05 {
                    (atmo / 0.05) * 0.04
                } else {
                    0.04 + 0.96 * ((atmo - 0.05) / 0.95).powf(0.7)
                };

                let airborne = (crack + fireball * 0.85 + shrapnel) * air_scale;
                let hull_input = sub_boom + fireball * 0.35;
                let hull_cutoff = 115.0 + 185.0 * atmo;
                let hull_muffled = hull_lp.lowpass(hull_input, hull_cutoff, sr);

                let hull_gain = 0.65 + 0.35 * atmo;
                let direct_sub = sub_boom * (0.20 + 0.80 * air_scale);

                (airborne + hull_muffled * hull_gain * (1.0 - air_scale * 0.65) + direct_sub * 0.55)
                    * tail_fade
            }
            VoiceKind::Splashdown {
                t,
                dur,
                thump_phase,
                bubble_p1,
                bubble_p2,
                spray_bp,
                spray_hp,
                foam_lp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }

                let white = rng.next_bipolar();
                let tail_fade = ((*dur - time) / 0.12).clamp(0.0, 1.0);

                // 1. Soft low-end hull thump: 95 Hz -> 42 Hz over 0.25 s
                let thump = if time < 0.25 {
                    let u = (time / 0.25).clamp(0.0, 1.0);
                    let freq = 42.0 + 53.0 * (1.0 - u).powf(1.6);
                    *thump_phase = (*thump_phase + TAU * freq * dt) % TAU;
                    let attack = (time / 0.008).min(1.0);
                    let decay = (-time * 10.5).exp() * (1.0 - u).powf(0.5);
                    let body = thump_phase.sin() * 0.78 + foam_lp.lowpass(white, 130.0, sr) * 0.85;
                    body * attack * decay * 0.90
                } else {
                    0.0
                };

                // 2. Foaming bandpass/highpass white-noise water spray rush (0.02..1.35 s)
                //    with bubbly amplitude modulation
                let spray = if (0.02..=1.35).contains(&time) {
                    let st = time - 0.02;
                    let su = (st / 1.33).clamp(0.0, 1.0);

                    // Dual asynchronous bubble LFOs create organic turbulent water/foam modulation
                    let f_b1 = 11.5 - 5.0 * su;
                    let f_b2 = 19.3 - 7.5 * su;
                    *bubble_p1 = (*bubble_p1 + TAU * f_b1 * dt) % TAU;
                    *bubble_p2 = (*bubble_p2 + TAU * f_b2 * dt) % TAU;
                    let bubble_mod =
                        0.68 + 0.20 * bubble_p1.sin() + 0.12 * bubble_p2.sin();

                    let center_hz = 1650.0 - 950.0 * su.powf(0.85);
                    let (_, bp_sig, _) = spray_bp.process(white, center_hz, 1.15, sr);
                    let hp_sig = spray_hp.highpass(white, 2100.0 + 700.0 * (1.0 - su), sr);

                    let attack = (st / 0.045).min(1.0);
                    let decay = (-st * 2.15).exp() * (1.0 - su).powf(0.55);
                    (bp_sig * 0.75 + hp_sig * 0.38) * bubble_mod * attack * decay * 0.85
                } else {
                    0.0
                };

                (thump + spray) * tail_fade
            }
            VoiceKind::LandingGear {
                t,
                dur,
                motor_phase,
                harm_phase,
                latch_p1,
                latch_p2,
                whirr_bp,
                latch_bp,
            } => {
                let time = *t;
                *t += dt;
                if time >= *dur {
                    return 0.0;
                }

                let white = rng.next_bipolar();
                let tail_fade = ((*dur - time) / 0.025).clamp(0.0, 1.0);

                // 1. Aerospace hydraulic actuator whirr: 220 Hz -> 340 Hz ramp over 0.00..0.34 s
                let whirr = if time < 0.35 {
                    let wu = (time / 0.34).clamp(0.0, 1.0);
                    let base_hz = 220.0 + 120.0 * wu;
                    *motor_phase = (*motor_phase + TAU * base_hz * dt) % TAU;
                    *harm_phase = (*harm_phase + TAU * (base_hz * 2.5) * dt) % TAU;

                    let attack = (time / 0.022).min(1.0);
                    let release = ((0.35 - time) / 0.04).clamp(0.0, 1.0);
                    let env = attack * release;

                    // Subtle hydraulic fluid hiss + servo whine harmonics
                    let (_, fluid_bp, _) = whirr_bp.process(white, 900.0 + 500.0 * wu, 2.0, sr);
                    let servo = motor_phase.sin() * 0.55
                        + (2.0 * *motor_phase).sin() * 0.22
                        + harm_phase.sin() * 0.16;
                    (servo * 0.38 + fluid_bp * 0.22) * env
                } else {
                    0.0
                };

                // 2. Mechanical end-stop lock clunk + metallic latch click (starts at 0.33 s)
                let latch = if time >= 0.33 {
                    let lt = time - 0.33;
                    *latch_p1 = (*latch_p1 + TAU * 310.0 * dt) % TAU;
                    *latch_p2 = (*latch_p2 + TAU * 1580.0 * dt) % TAU;

                    // Heavy mechanical end-stop clunk
                    let clunk_env = (lt / 0.002).min(1.0) * (-lt * 48.0).exp();
                    let clunk = latch_p1.sin() * clunk_env * 0.58;

                    // Crisp secondary metallic lock-pin click (12 ms after clunk)
                    let pin_env = if lt >= 0.012 {
                        let pt = lt - 0.012;
                        (-pt * 125.0).exp()
                    } else {
                        0.0
                    };
                    let (_, click_bp, _) = latch_bp.process(white, 2200.0, 2.6, sr);
                    let pin_click = (latch_p2.sin() * 0.45 + click_bp * 0.75) * pin_env * 0.52;

                    clunk + pin_click
                } else {
                    0.0
                };

                (whirr + latch) * tail_fade
            }
        }
    }
}

/// Real-time procedural DSP synthesizer for orbital rocket flight and VAB ambiance.
///
/// Purely mathematical and deterministic: can be driven either inside a real-time
/// `cpal` audio callback or directly in headless unit tests without audio hardware.
pub struct RocketSynth {
    sample_rate: f32,
    dt: f32,
    k_ctrl: f32,
    k_gain: f32,
    dc_r: f32,
    crackle_decay: f32,
    heat_decay: f32,
    hangar_lp_alpha: f32,
    rcs_hp_alpha: f32,
    rcs_svf_f: f32,
    rcs_svf_damp: f32,
    heat_hp_alpha: f32,

    // Control-rate cached dynamic curves & filter coefficients (updated every 32 samples)
    ctrl_countdown: u32,
    c_atmo_curve: f32,
    c_thrust_gain: f32,
    c_sub_svf_f: f32,
    c_sub_svf_damp: f32,
    c_crackle_svf_f: f32,
    c_crackle_svf_damp: f32,
    c_engine_atmo_alpha: f32,
    c_transonic_peak: f32,
    c_aero_svf_f: f32,
    c_aero_svf_damp: f32,
    c_heat_svf_f: f32,
    c_heat_svf_damp: f32,

    rng: XorShift64,

    // Target telemetry
    target: AudioTelemetry,

    // Exponentially slewed parameters (zero zipper noise)
    s_throttle: f32,
    s_thrust: f32,
    s_atmo: f32,
    s_q: f32,
    s_mach: f32,
    s_heat: f32,
    s_rcs: f32,
    s_hangar: f32,
    s_flight_active: f32,
    s_master_gain: f32,

    // Transonic crossing detector
    prev_mach: f32,
    mach_cooldown: f32,

    // Rocket engine roar DSP state
    pink_engine: PinkFilter,
    brown_state: f32,
    sub_svf: SvFilter,
    crackle_svf: SvFilter,
    crackle_env: f32,
    crackle_lfo_phase: f32,
    turbine_phase: f32,
    engine_atmo_lp: OnePole,

    // Aero / Max-Q buffet DSP state
    aero_svf: SvFilter,
    aero_buffet_phase: f32,

    // Reentry plasma crackle DSP state
    heat_svf: SvFilter,
    heat_hp: OnePole,
    heat_crackle_env: f32,

    // RCS cold-gas hiss DSP state
    rcs_svf: SvFilter,
    rcs_hp: OnePole,

    // VAB hangar ambient ventilation hum state
    hangar_lp: OnePole,
    hangar_p1: f32,
    hangar_p2: f32,

    // Master DC blocker (removes any sub-5Hz offset from nonlinear shaping)
    dc_x1: f32,
    dc_y1: f32,

    // Fixed-capacity one-shot voice pool (zero allocation)
    voices: [Option<VoiceKind>; MAX_VOICES],
}

impl RocketSynth {
    /// Creates a new deterministic synthesizer at the given sample rate (Hz).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        let dt = 1.0 / sr;
        let k_ctrl = 1.0 - (-dt / 0.025).exp();
        let k_gain = 1.0 - (-dt / 0.010).exp();
        let dc_r = 1.0 - (TAU * 5.0 / sr).min(0.05);
        let crackle_decay = (-dt * 42.0).exp();
        let heat_decay = (-dt * 65.0).exp();
        let hangar_lp_alpha = one_pole_alpha(190.0, sr);
        let rcs_hp_alpha = one_pole_alpha(2200.0, sr);
        let (rcs_svf_f, rcs_svf_damp) = svf_coeffs(3800.0, 1.2, sr);
        let heat_hp_alpha = one_pole_alpha(2600.0, sr);

        let mut synth = Self {
            sample_rate: sr,
            dt,
            k_ctrl,
            k_gain,
            dc_r,
            crackle_decay,
            heat_decay,
            hangar_lp_alpha,
            rcs_hp_alpha,
            rcs_svf_f,
            rcs_svf_damp,
            heat_hp_alpha,
            ctrl_countdown: 0,
            c_atmo_curve: 1.0,
            c_thrust_gain: 0.0,
            c_sub_svf_f: 0.01,
            c_sub_svf_damp: 1.0 / 1.35,
            c_crackle_svf_f: 0.05,
            c_crackle_svf_damp: 1.0 / 1.25,
            c_engine_atmo_alpha: one_pole_alpha(6540.0, sr),
            c_transonic_peak: 0.0,
            c_aero_svf_f: 0.05,
            c_aero_svf_damp: 1.0 / 1.1,
            c_heat_svf_f: 0.15,
            c_heat_svf_damp: 1.0 / 1.5,
            rng: XorShift64::new(0xA5A5_1337_C0DE_5EED),
            target: AudioTelemetry {
                master_volume: 1.0,
                ..AudioTelemetry::default()
            },
            s_throttle: 0.0,
            s_thrust: 0.0,
            s_atmo: 1.0,
            s_q: 0.0,
            s_mach: 0.0,
            s_heat: 0.0,
            s_rcs: 0.0,
            s_hangar: 0.0,
            s_flight_active: 1.0,
            s_master_gain: 1.0,
            prev_mach: 0.0,
            mach_cooldown: 0.0,
            pink_engine: PinkFilter::default(),
            brown_state: 0.0,
            sub_svf: SvFilter::default(),
            crackle_svf: SvFilter::default(),
            crackle_env: 0.0,
            crackle_lfo_phase: 0.0,
            turbine_phase: 0.0,
            engine_atmo_lp: OnePole::default(),
            aero_svf: SvFilter::default(),
            aero_buffet_phase: 0.0,
            heat_svf: SvFilter::default(),
            heat_hp: OnePole::default(),
            heat_crackle_env: 0.0,
            rcs_svf: SvFilter::default(),
            rcs_hp: OnePole::default(),
            hangar_lp: OnePole::default(),
            hangar_p1: 0.0,
            hangar_p2: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            voices: [const { None }; MAX_VOICES],
        };
        synth.refresh_control_coeffs();
        synth
    }

    /// Recomputes slow control-rate curves and dynamic filter coefficients (~1.5 kHz).
    #[inline]
    fn refresh_control_coeffs(&mut self) {
        let sr = self.sample_rate;
        let power = self.s_thrust;
        let atmo = self.s_atmo;

        self.c_atmo_curve = atmo.powf(0.65);
        self.c_thrust_gain = power.powf(0.75);

        let sub_cutoff = 45.0 + 135.0 * power;
        let (sub_f, sub_d) = svf_coeffs(sub_cutoff, 1.35, sr);
        self.c_sub_svf_f = sub_f;
        self.c_sub_svf_damp = sub_d;

        let crackle_fc = 250.0 + 650.0 * (0.4 + 0.6 * power);
        let (cr_f, cr_d) = svf_coeffs(crackle_fc, 1.25, sr);
        self.c_crackle_svf_f = cr_f;
        self.c_crackle_svf_damp = cr_d;

        let cutoff_hz = 140.0 + 6400.0 * atmo * atmo;
        self.c_engine_atmo_alpha = one_pole_alpha(cutoff_hz, sr);

        let mach_dist = (self.s_mach - 1.05) / 0.25;
        let transonic_peak = (-0.5 * mach_dist * mach_dist).exp();
        self.c_transonic_peak = transonic_peak;

        let center_hz = (240.0 + 950.0 * self.s_q + 420.0 * transonic_peak).clamp(180.0, 2600.0);
        let q_res = 1.1 + 1.1 * transonic_peak;
        let (aero_f, aero_d) = svf_coeffs(center_hz, q_res, sr);
        self.c_aero_svf_f = aero_f;
        self.c_aero_svf_damp = aero_d;

        let (heat_f, heat_d) = svf_coeffs(1100.0 + 1600.0 * self.s_heat, 1.5, sr);
        self.c_heat_svf_f = heat_f;
        self.c_heat_svf_damp = heat_d;
    }

    /// Returns the synthesizer sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Updates continuous flight/UI telemetry targets (sanitizing non-finite inputs).
    pub fn set_telemetry(&mut self, telemetry: AudioTelemetry) {
        self.target = AudioTelemetry {
            throttle: sanitize_unit(telemetry.throttle),
            thrust_fraction: sanitize_unit(telemetry.thrust_fraction),
            atmo_density_norm: sanitize_unit(telemetry.atmo_density_norm),
            dynamic_pressure_norm: sanitize_unit(telemetry.dynamic_pressure_norm),
            mach: sanitize_nonneg(telemetry.mach).min(40.0),
            heat_norm: sanitize_unit(telemetry.heat_norm),
            rcs_active: sanitize_unit(telemetry.rcs_active),
            paused: telemetry.paused,
            in_hangar: telemetry.in_hangar,
            master_volume: sanitize_unit(telemetry.master_volume),
            muted: telemetry.muted,
        };
    }

    /// Triggers a discrete one-shot procedural sound event.
    pub fn trigger(&mut self, event: SoundEvent) {
        let voice = match event {
            SoundEvent::StageSeparate => VoiceKind::StageSeparate {
                t: 0.0,
                dur: 0.72,
                p1: 0.0,
                p2: 0.0,
                p3: 0.0,
                bp: SvFilter::default(),
                lp: OnePole::default(),
            },
            SoundEvent::EngineIgnition => VoiceKind::EngineIgnition {
                t: 0.0,
                dur: 0.85,
                phase: 0.0,
                bp: SvFilter::default(),
                lp: OnePole::default(),
            },
            SoundEvent::EngineFlameout => VoiceKind::EngineFlameout {
                t: 0.0,
                dur: 0.90,
                chug_phase: 0.0,
                whine_phase: 0.0,
                lp: OnePole::default(),
            },
            SoundEvent::AttachPart => VoiceKind::PartClick {
                t: 0.0,
                dur: 0.10,
                attach: true,
                p1: 0.0,
                p2: 0.0,
                bp: SvFilter::default(),
            },
            SoundEvent::DetachPart => VoiceKind::PartClick {
                t: 0.0,
                dur: 0.11,
                attach: false,
                p1: 0.0,
                p2: 0.0,
                bp: SvFilter::default(),
            },
            SoundEvent::UiClick => VoiceKind::UiClick {
                t: 0.0,
                dur: 0.045,
                phase: 0.0,
            },
            SoundEvent::OrbitAchieved => VoiceKind::OrbitAchieved {
                t: 0.0,
                dur: 2.60,
                phases: [0.0; 4],
                shimmer_phase: 0.0,
            },
            SoundEvent::WarningBeep => VoiceKind::WarningBeep {
                t: 0.0,
                dur: 0.26,
                phase: 0.0,
            },
            SoundEvent::Explosion => VoiceKind::Explosion {
                t: 0.0,
                dur: 1.75,
                sub_phase: 0.0,
                brown: 0.0,
                pink: PinkFilter::default(),
                fire_lp: OnePole::default(),
                shrapnel_hp: OnePole::default(),
                shrapnel_bp: SvFilter::default(),
                shrapnel_env: 0.0,
                crack_hp: OnePole::default(),
                hull_lp: OnePole::default(),
            },
            SoundEvent::Splashdown => VoiceKind::Splashdown {
                t: 0.0,
                dur: 1.45,
                thump_phase: 0.0,
                bubble_p1: 0.0,
                bubble_p2: 0.0,
                spray_bp: SvFilter::default(),
                spray_hp: OnePole::default(),
                foam_lp: OnePole::default(),
            },
            SoundEvent::LandingGear => VoiceKind::LandingGear {
                t: 0.0,
                dur: 0.42,
                motor_phase: 0.0,
                harm_phase: 0.0,
                latch_p1: 0.0,
                latch_p2: 0.0,
                whirr_bp: SvFilter::default(),
                latch_bp: SvFilter::default(),
            },
        };
        self.spawn_voice(voice);
    }

    /// Renders a single mono sample in `[-1.0, 1.0]`.
    pub fn next_sample(&mut self) -> f32 {
        let sr = self.sample_rate;
        let dt = self.dt;
        let k_ctrl = self.k_ctrl;
        let k_gain = self.k_gain;

        self.s_throttle += k_ctrl * (self.target.throttle - self.s_throttle);
        self.s_thrust += k_ctrl * (self.target.thrust_fraction - self.s_thrust);
        self.s_atmo += k_ctrl * (self.target.atmo_density_norm - self.s_atmo);
        self.s_q += k_ctrl * (self.target.dynamic_pressure_norm - self.s_q);
        self.s_mach += k_ctrl * (self.target.mach - self.s_mach);
        self.s_heat += k_ctrl * (self.target.heat_norm - self.s_heat);
        self.s_rcs += k_ctrl * (self.target.rcs_active - self.s_rcs);

        let hangar_target = if self.target.in_hangar { 1.0 } else { 0.0 };
        self.s_hangar += k_ctrl * (hangar_target - self.s_hangar);

        let flight_target = if self.target.paused || self.target.in_hangar {
            0.0
        } else {
            1.0
        };
        self.s_flight_active += k_gain * (flight_target - self.s_flight_active);

        let gain_target = if self.target.muted {
            0.0
        } else {
            self.target.master_volume
        };
        self.s_master_gain += k_gain * (gain_target - self.s_master_gain);

        // Update slow nonlinear curves & dynamic filter coefficients at control rate (every 32 samples)
        if self.ctrl_countdown == 0 {
            self.refresh_control_coeffs();
            self.ctrl_countdown = CTRL_BLOCK_SIZE - 1;
        } else {
            self.ctrl_countdown -= 1;
        }

        // Automatic transonic Mach 1.0 shock thump (when flying in atmosphere)
        if self.mach_cooldown > 0.0 {
            self.mach_cooldown = (self.mach_cooldown - dt).max(0.0);
        }
        if !self.target.paused
            && !self.target.in_hangar
            && self.s_atmo > 0.05
            && self.mach_cooldown <= 0.0
            && ((self.prev_mach < 1.0 && self.s_mach >= 1.0)
                || (self.prev_mach > 1.0 && self.s_mach <= 1.0))
        {
            self.mach_cooldown = 1.5;
            self.spawn_voice(VoiceKind::MachThump {
                t: 0.0,
                dur: 0.45,
                phase: 0.0,
                lp: OnePole::default(),
            });
        }
        self.prev_mach = self.s_mach;

        // 1. Flight continuous layers (engine roar, Max-Q aero buffet, reentry plasma, RCS)
        let mut flight_mix = 0.0;
        if self.s_flight_active > 1e-5 {
            flight_mix += self.render_engine_roar(dt);
            flight_mix += self.render_aero_buffet(dt);
            flight_mix += self.render_reentry_heat();
            flight_mix += self.render_rcs_hiss();
            flight_mix *= self.s_flight_active;
        }

        // 2. VAB hangar ambient ventilation hum
        let mut hangar_mix = 0.0;
        if self.s_hangar > 1e-5 {
            hangar_mix = self.render_hangar_ambient(dt) * self.s_hangar;
        }

        // 3. One-shot procedural voices
        let mut world_voices = 0.0;
        let mut ui_voices = 0.0;
        let atmo_density = self.s_atmo;
        for slot in &mut self.voices {
            if let Some(voice) = slot {
                let sample = voice.next_sample(dt, sr, atmo_density, &mut self.rng);
                if voice.is_ui_or_cockpit() {
                    ui_voices += sample;
                } else if voice.has_custom_atmo_acoustics() {
                    world_voices += sample;
                } else {
                    // World events still transmit muffled vibration through the hull in vacuum
                    let hull_transmission = 0.25 + 0.75 * atmo_density;
                    world_voices += sample * hull_transmission;
                }
                if voice.is_done() {
                    *slot = None;
                }
            }
        }

        // Combine mixes
        let raw = flight_mix + hangar_mix + world_voices + ui_voices;

        // Subtle DC blocker (~5 Hz high-pass)
        let dc_clean = raw - self.dc_x1 + self.dc_r * self.dc_y1;
        self.dc_x1 = raw;
        self.dc_y1 = if dc_clean.is_finite() { dc_clean } else { 0.0 };

        // Hard mute short-circuit after advancing state so muting produces exact 0.0
        if self.target.muted && self.s_master_gain < 1e-4 {
            return 0.0;
        }

        let scaled = dc_clean * self.s_master_gain;
        // Fast Padé soft-clipping limiter: guarantees |out| <= 1.0 and smooth saturation
        if scaled.is_finite() {
            fast_tanh(scaled)
        } else {
            0.0
        }
    }

    /// Fills an interleaved output buffer (`channels` >= 1) with rendered samples.
    pub fn render_interleaved(&mut self, out: &mut [f32], channels: usize) {
        let ch = channels.max(1);
        for frame in out.chunks_mut(ch) {
            let s = self.next_sample();
            for sample in frame.iter_mut() {
                *sample = s;
            }
        }
    }

    fn spawn_voice(&mut self, voice: VoiceKind) {
        // First try an empty slot
        for slot in &mut self.voices {
            if slot.is_none() {
                *slot = Some(voice);
                return;
            }
        }
        // Otherwise steal the oldest active voice
        let mut oldest_idx = 0;
        let mut oldest_age = -1.0_f32;
        for (i, slot) in self.voices.iter().enumerate() {
            if let Some(v) = slot {
                let age = v.age();
                if age > oldest_age {
                    oldest_age = age;
                    oldest_idx = i;
                }
            }
        }
        self.voices[oldest_idx] = Some(voice);
    }

    /// Multi-band rocket engine roar with real space acoustics:
    /// - Brown/pink noise sub-bass rumble (45–180 Hz resonant low-pass)
    /// - Shock-diamond crackling burst modulator (250–900 Hz bandpass)
    /// - Subtle turbopump whine harmonic
    /// - Smooth atmospheric low-pass + attenuation down to ~140 Hz hull rumble in vacuum
    fn render_engine_roar(&mut self, dt: f32) -> f32 {
        // Sound power strictly follows actual active thrust (throttle only colors timbre when thrust > 0)
        let power = self.s_thrust;
        if power <= 1e-4 {
            return 0.0;
        }

        let white = self.rng.next_bipolar();
        let pink = self.pink_engine.process(white);

        // Leaky brown noise integrator for deep rocket chest rumble
        self.brown_state = (self.brown_state * 0.985 + white * 0.14).clamp(-1.5, 1.5);

        // Resonant sub-bass low-pass (45..180 Hz scaled by thrust, coeffs cached at control rate)
        let (sub_lp, _, _) = self.sub_svf.process_coeffs(
            self.brown_state * 0.8 + pink * 0.6,
            self.c_sub_svf_f,
            self.c_sub_svf_damp,
        );

        // Shock-diamond crackling bursts (250..900 Hz)
        self.crackle_lfo_phase = (self.crackle_lfo_phase + TAU * (14.0 + 22.0 * power) * dt) % TAU;
        if self.rng.next_unipolar() > 0.965 - 0.045 * power {
            self.crackle_env = (self.crackle_env + 0.65 + 0.35 * self.rng.next_unipolar()).min(1.6);
        }
        self.crackle_env *= self.crackle_decay;
        let crackle_mod = 0.35 + 0.65 * self.crackle_env + 0.25 * self.crackle_lfo_phase.sin().abs();
        let (_, crackle_bp, _) = self.crackle_svf.process_coeffs(
            pink * 1.4 + white * 0.5,
            self.c_crackle_svf_f,
            self.c_crackle_svf_damp,
        );
        let crackle = crackle_bp * crackle_mod;

        // Subtle turbopump sine+triangle harmonic whine (320..980 Hz)
        let turbine_hz = 320.0 + 660.0 * (0.3 * self.s_throttle + 0.7 * self.s_thrust);
        self.turbine_phase = (self.turbine_phase + TAU * turbine_hz * dt) % TAU;
        let tri = 1.0 - 2.0 * (self.turbine_phase * FRAC_1_PI - 1.0).abs();
        let turbine = (self.turbine_phase.sin() * 0.6 + tri * 0.4) * 0.055 * power;

        // Real space acoustics (curves & LP alpha updated at 1.5 kHz control rate)
        let atmo_curve = self.c_atmo_curve;
        let external_roar = (sub_lp * 0.85 + crackle * 0.95 + pink * 0.35) * atmo_curve;
        let hull_rumble = (sub_lp * 0.55 + turbine * 0.9) * (0.28 + 0.35 * atmo_curve);

        let filtered_ext = self
            .engine_atmo_lp
            .lowpass_alpha(external_roar + turbine * atmo_curve, self.c_engine_atmo_alpha);

        (filtered_ext + hull_rumble) * self.c_thrust_gain * 0.85
    }

    /// Aerodynamic wind & Max-Q buffet noise, peaking through the transonic regime (Mach 0.9–1.2).
    fn render_aero_buffet(&mut self, dt: f32) -> f32 {
        let q = self.s_q;
        let atmo = self.s_atmo;
        if q <= 1e-4 || atmo <= 1e-4 {
            return 0.0;
        }

        let transonic_peak = self.c_transonic_peak;

        // Low-frequency structural buffet modulation (7–16 Hz)
        self.aero_buffet_phase =
            (self.aero_buffet_phase + TAU * (7.5 + 8.5 * transonic_peak) * dt) % TAU;
        let buffet_mod = 0.72 + 0.28 * self.aero_buffet_phase.sin() * (0.4 + 0.6 * transonic_peak);

        let white = self.rng.next_bipolar();
        let (lp, bp, _) = self
            .aero_svf
            .process_coeffs(white, self.c_aero_svf_f, self.c_aero_svf_damp);

        let wind = bp * 0.75 + lp * (0.45 + 0.40 * transonic_peak);
        wind * buffet_mod * q * (0.35 + 0.65 * atmo) * (0.55 + 0.55 * transonic_peak) * 0.65
    }

    /// Reentry aerothermal plasma crackle & ionized hiss.
    fn render_reentry_heat(&mut self) -> f32 {
        let heat = self.s_heat;
        if heat <= 1e-4 {
            return 0.0;
        }
        let white = self.rng.next_bipolar();
        if self.rng.next_unipolar() > 0.975 - 0.05 * heat {
            self.heat_crackle_env = (self.heat_crackle_env + 0.8).min(1.5);
        }
        self.heat_crackle_env *= self.heat_decay;

        let (_, bp, _) = self
            .heat_svf
            .process_coeffs(white, self.c_heat_svf_f, self.c_heat_svf_damp);
        let sizzle = self.heat_hp.highpass_alpha(white, self.heat_hp_alpha) * self.heat_crackle_env;

        (bp * 0.45 + sizzle * 0.65) * heat * heat * 0.55
    }

    /// Cold-gas nitrogen RCS thruster high-pressure hiss.
    fn render_rcs_hiss(&mut self) -> f32 {
        let rcs = self.s_rcs;
        if rcs <= 1e-4 {
            return 0.0;
        }
        let white = self.rng.next_bipolar();
        let hp = self.rcs_hp.highpass_alpha(white, self.rcs_hp_alpha);
        let (_, bp, _) = self
            .rcs_svf
            .process_coeffs(hp, self.rcs_svf_f, self.rcs_svf_damp);
        // Audible via hull valve conduction even in vacuum
        let atmo_boost = 0.55 + 0.45 * self.s_atmo;
        (bp * 0.7 + hp * 0.25) * rcs * atmo_boost * 0.32
    }

    /// Subtle Vehicle Assembly Building ambient HVAC ventilation hum.
    fn render_hangar_ambient(&mut self, dt: f32) -> f32 {
        let white = self.rng.next_bipolar();
        let air = self.hangar_lp.lowpass_alpha(white, self.hangar_lp_alpha);
        self.hangar_p1 = (self.hangar_p1 + TAU * 60.0 * dt) % TAU;
        self.hangar_p2 = (self.hangar_p2 + TAU * 120.0 * dt) % TAU;
        let hum = self.hangar_p1.sin() * 0.014 + self.hangar_p2.sin() * 0.006;
        air * 0.09 + hum
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SR: f32 = 48_000.0;

    fn render_samples(synth: &mut RocketSynth, count: usize) -> Vec<f32> {
        (0..count).map(|_| synth.next_sample()).collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    /// Measures high-frequency energy via first-order difference RMS (`s[n] - s[n-1]`),
    /// which acts as a +6 dB/oct high-pass differentiator.
    fn high_freq_energy(samples: &[f32]) -> f32 {
        if samples.len() < 2 {
            return 0.0;
        }
        let sum_sq: f64 = samples
            .windows(2)
            .map(|w| {
                let d = (w[1] - w[0]) as f64;
                d * d
            })
            .sum();
        (sum_sq / (samples.len() - 1) as f64).sqrt() as f32
    }

    #[test]
    fn samples_are_always_finite_and_bounded_under_extreme_stress() {
        let mut synth = RocketSynth::new(TEST_SR);
        // Push extreme telemetry + NaN/Inf edge values + burst of every sound event
        synth.set_telemetry(AudioTelemetry {
            throttle: 1.0,
            thrust_fraction: 1.0,
            atmo_density_norm: 1.0,
            dynamic_pressure_norm: 1.0,
            mach: 1.05,
            heat_norm: 1.0,
            rcs_active: 1.0,
            paused: false,
            in_hangar: false,
            master_volume: 1.0,
            muted: false,
        });
        for event in [
            SoundEvent::EngineIgnition,
            SoundEvent::StageSeparate,
            SoundEvent::EngineFlameout,
            SoundEvent::AttachPart,
            SoundEvent::DetachPart,
            SoundEvent::UiClick,
            SoundEvent::OrbitAchieved,
            SoundEvent::WarningBeep,
            SoundEvent::Explosion,
            SoundEvent::Splashdown,
            SoundEvent::LandingGear,
        ] {
            synth.trigger(event);
        }

        let samples = render_samples(&mut synth, 24_000);
        assert!(rms(&samples) > 0.05, "expected substantial signal under full load");
        for (i, &s) in samples.iter().enumerate() {
            assert!(s.is_finite(), "non-finite sample at index {i}: {s}");
            assert!(s.abs() <= 1.0, "sample exceeded [-1, 1] at index {i}: {s}");
        }

        // Also test NaN/Inf telemetry inputs do not poison filter state
        synth.set_telemetry(AudioTelemetry {
            throttle: f32::NAN,
            thrust_fraction: f32::INFINITY,
            atmo_density_norm: f32::NEG_INFINITY,
            dynamic_pressure_norm: f32::NAN,
            mach: f32::INFINITY,
            heat_norm: f32::NAN,
            rcs_active: f32::NAN,
            paused: false,
            in_hangar: false,
            master_volume: f32::NAN,
            muted: false,
        });
        let poisoned_check = render_samples(&mut synth, 4_096);
        for (i, &s) in poisoned_check.iter().enumerate() {
            assert!(s.is_finite(), "non-finite sample after NaN telemetry at {i}: {s}");
            assert!(s.abs() <= 1.0, "out-of-bounds sample after NaN telemetry at {i}: {s}");
        }
    }

    #[test]
    fn vacuum_muffling_reduces_high_frequency_energy_vs_sea_level() {
        // Sea level full-thrust engine roar
        let mut sea_synth = RocketSynth::new(TEST_SR);
        sea_synth.set_telemetry(AudioTelemetry {
            throttle: 1.0,
            thrust_fraction: 1.0,
            atmo_density_norm: 1.0,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        // Warm up slewers (200 ms)
        let _ = render_samples(&mut sea_synth, 9_600);
        let sea_samples = render_samples(&mut sea_synth, 24_000);

        // Vacuum full-thrust engine roar
        let mut vac_synth = RocketSynth::new(TEST_SR);
        vac_synth.set_telemetry(AudioTelemetry {
            throttle: 1.0,
            thrust_fraction: 1.0,
            atmo_density_norm: 0.0,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        let _ = render_samples(&mut vac_synth, 9_600);
        let vac_samples = render_samples(&mut vac_synth, 24_000);

        let sea_hf = high_freq_energy(&sea_samples);
        let vac_hf = high_freq_energy(&vac_samples);
        let vac_rms = rms(&vac_samples);

        assert!(
            vac_rms > 0.005,
            "vacuum should still preserve muffled hull-conducted rumble (got rms={vac_rms})"
        );
        assert!(
            vac_hf < sea_hf * 0.35,
            "vacuum high-frequency energy ({vac_hf}) must be dramatically muffled vs sea level ({sea_hf})"
        );
    }

    #[test]
    fn ignition_and_stage_separation_produce_energy_and_decay_cleanly() {
        for event in [SoundEvent::EngineIgnition, SoundEvent::StageSeparate] {
            let mut synth = RocketSynth::new(TEST_SR);
            synth.set_telemetry(AudioTelemetry {
                atmo_density_norm: 1.0,
                master_volume: 1.0,
                ..AudioTelemetry::default()
            });
            synth.trigger(event);

            // Attack/body window (first 250 ms)
            let attack_block = render_samples(&mut synth, 12_000);
            // Mid/late body (next 850 ms -> past total voice duration)
            let _ = render_samples(&mut synth, 40_800);
            // Post-decay silence tail (after 1.1 s)
            let tail_block = render_samples(&mut synth, 9_600);

            let attack_rms = rms(&attack_block);
            let tail_rms = rms(&tail_block);

            assert!(
                attack_rms > 0.04,
                "{event:?} should produce clear transient energy (got rms={attack_rms})"
            );
            assert!(
                tail_rms < 1e-4,
                "{event:?} should decay cleanly to silence (got tail_rms={tail_rms})"
            );
        }
    }

    #[test]
    fn orbit_achieved_chime_produces_harmonic_signal() {
        let mut synth = RocketSynth::new(TEST_SR);
        synth.set_telemetry(AudioTelemetry {
            atmo_density_norm: 0.0, // Even in vacuum, OrbitAchieved must ring clearly!
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        synth.trigger(SoundEvent::OrbitAchieved);

        // Skip initial arpeggio ramp (0.4 s), capture 1.0 s of sustained C-E-G-B chord
        let _ = render_samples(&mut synth, 19_200);
        let chord_samples = render_samples(&mut synth, 48_000);

        let chord_rms = rms(&chord_samples);
        assert!(
            chord_rms > 0.05,
            "OrbitAchieved chime should produce clearly audible harmonic energy in vacuum (rms={chord_rms})"
        );

        // Check DFT magnitude at C4 (261.63 Hz) and E4 (329.63 Hz) vs an off-chord dissonance (300 Hz)
        let dft_mag = |freq_hz: f32| -> f32 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &s) in chord_samples.iter().enumerate() {
                let angle = (TAU as f64) * (freq_hz as f64) * (n as f64) / (TEST_SR as f64);
                re += (s as f64) * angle.cos();
                im -= (s as f64) * angle.sin();
            }
            ((re * re + im * im).sqrt() / chord_samples.len() as f64) as f32
        };

        let c4 = dft_mag(261.6256);
        let e4 = dft_mag(329.6276);
        let g4 = dft_mag(391.9954);
        let b4 = dft_mag(493.8833);
        let off = dft_mag(300.0);

        assert!(c4 > off * 8.0, "expected strong C4 harmonic ({c4} vs off {off})");
        assert!(e4 > off * 8.0, "expected strong E4 harmonic ({e4} vs off {off})");
        assert!(g4 > off * 8.0, "expected strong G4 harmonic ({g4} vs off {off})");
        assert!(b4 > off * 8.0, "expected strong B4 harmonic ({b4} vs off {off})");
    }

    #[test]
    fn mute_outputs_exact_zero() {
        let mut synth = RocketSynth::new(TEST_SR);
        synth.set_telemetry(AudioTelemetry {
            throttle: 1.0,
            thrust_fraction: 1.0,
            atmo_density_norm: 1.0,
            dynamic_pressure_norm: 1.0,
            mach: 1.0,
            heat_norm: 1.0,
            rcs_active: 1.0,
            paused: false,
            in_hangar: false,
            master_volume: 1.0,
            muted: true,
        });
        synth.trigger(SoundEvent::EngineIgnition);
        synth.trigger(SoundEvent::OrbitAchieved);

        // Allow 120 ms for smooth gain ramp to settle to zero
        let _ = render_samples(&mut synth, 6_000);
        let muted_block = render_samples(&mut synth, 8_192);
        for (i, &s) in muted_block.iter().enumerate() {
            assert_eq!(s, 0.0, "muted output must be exact 0.0 at sample {i}, got {s}");
        }
    }

    #[test]
    fn interleaved_stereo_render_matches_bounded_dual_mono() {
        let mut synth = RocketSynth::new(TEST_SR);
        synth.set_telemetry(AudioTelemetry {
            in_hangar: true,
            master_volume: 0.8,
            ..AudioTelemetry::default()
        });
        synth.trigger(SoundEvent::AttachPart);

        let mut buf = vec![0.0_f32; 2048];
        synth.render_interleaved(&mut buf, 2);

        for frame in buf.as_chunks::<2>().0 {
            assert_eq!(frame[0], frame[1]);
            assert!(frame[0].is_finite() && frame[0].abs() <= 1.0);
        }
        assert!(rms(&buf) > 0.001);
    }

    #[test]
    fn transonic_mach_crossing_and_max_q_buffet_generate_energy() {
        let mut synth = RocketSynth::new(TEST_SR);
        synth.set_telemetry(AudioTelemetry {
            atmo_density_norm: 0.7,
            dynamic_pressure_norm: 0.9,
            mach: 0.85,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        let subsonic = render_samples(&mut synth, 12_000);

        // Cross Mach 1.0 -> triggers MachThump + transonic aero buffet peak
        synth.set_telemetry(AudioTelemetry {
            atmo_density_norm: 0.7,
            dynamic_pressure_norm: 0.9,
            mach: 1.05,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        let transonic = render_samples(&mut synth, 12_000);

        assert!(rms(&subsonic) > 0.01, "expected aero wind energy");
        assert!(
            rms(&transonic) > rms(&subsonic),
            "transonic Mach 1 crossing should increase buffet/thump energy ({} vs {})",
            rms(&transonic),
            rms(&subsonic)
        );
    }

    #[test]
    fn stage1_events_roundtrip_tags_render_bounded_stereo_and_decay_to_silence() {
        let cases = [
            (SoundEvent::Explosion, 9_u8, 1.85_f32),
            (SoundEvent::Splashdown, 10_u8, 1.55_f32),
            (SoundEvent::LandingGear, 11_u8, 0.55_f32),
        ];

        for (event, expected_tag, active_duration_s) in cases {
            assert_eq!(event.to_tag(), expected_tag);
            assert_eq!(SoundEvent::from_tag(expected_tag), Some(event));

            let mut synth = RocketSynth::new(TEST_SR);
            synth.set_telemetry(AudioTelemetry {
                atmo_density_norm: 1.0,
                master_volume: 1.0,
                ..AudioTelemetry::default()
            });
            synth.trigger(event);

            let active_frames = (active_duration_s * TEST_SR) as usize;
            let mut active_stereo = vec![0.0_f32; active_frames * 2];
            synth.render_interleaved(&mut active_stereo, 2);

            for (i, frame) in active_stereo.as_chunks::<2>().0.iter().enumerate() {
                assert_eq!(frame[0], frame[1], "{event:?} stereo channel mismatch at frame {i}");
                assert!(
                    frame[0].is_finite() && frame[0].abs() <= 1.0,
                    "{event:?} out-of-bounds/non-finite sample at frame {i}: {}",
                    frame[0]
                );
            }
            let active_rms = rms(&active_stereo);
            assert!(
                active_rms > 0.03,
                "{event:?} should produce clear audible stereo energy (got rms={active_rms})"
            );

            // Allow DC blocker (~5 Hz) to settle after voice completion, then verify silence tail
            let _ = render_samples(&mut synth, 24_000);
            let mut tail_stereo = vec![0.0_f32; 9_600 * 2];
            synth.render_interleaved(&mut tail_stereo, 2);
            let tail_rms = rms(&tail_stereo);
            assert!(
                tail_rms < 1e-4,
                "{event:?} should decay cleanly to silence (got tail_rms={tail_rms})"
            );
        }

        // Verify invalid tags still return None
        assert_eq!(SoundEvent::from_tag(0), None);
        assert_eq!(SoundEvent::from_tag(12), None);
    }

    #[test]
    fn vacuum_muffling_reduces_explosion_high_frequency_energy_vs_sea_level() {
        // Sea-level detonation (atmo = 1.0): full crack + shockwave + fireball + shrapnel
        let mut sea_synth = RocketSynth::new(TEST_SR);
        sea_synth.set_telemetry(AudioTelemetry {
            atmo_density_norm: 1.0,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        // Warm up parameter slewers so s_atmo is settled at 1.0
        let _ = render_samples(&mut sea_synth, 9_600);
        sea_synth.trigger(SoundEvent::Explosion);
        let sea_samples = render_samples(&mut sea_synth, 48_000);

        // Vacuum detonation (atmo = 0.0 < 0.05): muffled hull-conducted shockwave thud
        let mut vac_synth = RocketSynth::new(TEST_SR);
        vac_synth.set_telemetry(AudioTelemetry {
            atmo_density_norm: 0.0,
            master_volume: 1.0,
            ..AudioTelemetry::default()
        });
        // Warm up parameter slewers so s_atmo settles cleanly below 0.05
        let _ = render_samples(&mut vac_synth, 14_400);
        vac_synth.trigger(SoundEvent::Explosion);
        let vac_samples = render_samples(&mut vac_synth, 48_000);

        let sea_hf = high_freq_energy(&sea_samples);
        let vac_hf = high_freq_energy(&vac_samples);
        let sea_rms = rms(&sea_samples);
        let vac_rms = rms(&vac_samples);

        assert!(
            sea_rms > 0.08,
            "sea-level Explosion should produce strong energy (got rms={sea_rms})"
        );
        assert!(
            vac_rms > 0.02,
            "vacuum Explosion should retain muffled hull-conducted shockwave thud (got rms={vac_rms})"
        );
        assert!(
            vac_hf < sea_hf * 0.25,
            "vacuum Explosion high-frequency energy ({vac_hf}) must be strongly attenuated vs sea level ({sea_hf})"
        );
    }
}
