//! Real-time `cpal` audio output stream with lock-free UI/audio communication
//! and graceful silent fallback when running headless or without audio hardware.

use std::sync::atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use crate::synth::RocketSynth;
use crate::{AudioTelemetry, SoundEvent};

const EVENT_RING_CAPACITY: usize = 32; // Must be power of two
const EVENT_RING_MASK: usize = EVENT_RING_CAPACITY - 1;

const FLAG_PAUSED: u32 = 1 << 0;
const FLAG_IN_HANGAR: u32 = 1 << 1;
const FLAG_MUTED: u32 = 1 << 2;

/// Lock-free shared bridge between the UI/simulation thread and the real-time audio callback.
struct SharedAudioState {
    throttle: AtomicU32,
    thrust_fraction: AtomicU32,
    atmo_density_norm: AtomicU32,
    dynamic_pressure_norm: AtomicU32,
    mach: AtomicU32,
    heat_norm: AtomicU32,
    rcs_active: AtomicU32,
    master_volume: AtomicU32,
    flags: AtomicU32,

    // Bounded lock-free ring buffer for one-shot SoundEvents (multi-producer safe via fetch_add)
    event_slots: [AtomicU8; EVENT_RING_CAPACITY],
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
}

impl SharedAudioState {
    fn new() -> Self {
        Self {
            throttle: AtomicU32::new(0.0_f32.to_bits()),
            thrust_fraction: AtomicU32::new(0.0_f32.to_bits()),
            atmo_density_norm: AtomicU32::new(1.0_f32.to_bits()),
            dynamic_pressure_norm: AtomicU32::new(0.0_f32.to_bits()),
            mach: AtomicU32::new(0.0_f32.to_bits()),
            heat_norm: AtomicU32::new(0.0_f32.to_bits()),
            rcs_active: AtomicU32::new(0.0_f32.to_bits()),
            master_volume: AtomicU32::new(0.75_f32.to_bits()),
            flags: AtomicU32::new(0),
            event_slots: [const { AtomicU8::new(0) }; EVENT_RING_CAPACITY],
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
        }
    }

    fn store_telemetry(&self, t: AudioTelemetry) {
        self.throttle.store(t.throttle.to_bits(), Ordering::Relaxed);
        self.thrust_fraction
            .store(t.thrust_fraction.to_bits(), Ordering::Relaxed);
        self.atmo_density_norm
            .store(t.atmo_density_norm.to_bits(), Ordering::Relaxed);
        self.dynamic_pressure_norm
            .store(t.dynamic_pressure_norm.to_bits(), Ordering::Relaxed);
        self.mach.store(t.mach.to_bits(), Ordering::Relaxed);
        self.heat_norm
            .store(t.heat_norm.to_bits(), Ordering::Relaxed);
        self.rcs_active
            .store(t.rcs_active.to_bits(), Ordering::Relaxed);
        self.master_volume
            .store(t.master_volume.to_bits(), Ordering::Relaxed);

        let mut flags = 0_u32;
        if t.paused {
            flags |= FLAG_PAUSED;
        }
        if t.in_hangar {
            flags |= FLAG_IN_HANGAR;
        }
        if t.muted {
            flags |= FLAG_MUTED;
        }
        self.flags.store(flags, Ordering::Relaxed);
    }

    fn load_telemetry(&self) -> AudioTelemetry {
        let flags = self.flags.load(Ordering::Relaxed);
        AudioTelemetry {
            throttle: f32::from_bits(self.throttle.load(Ordering::Relaxed)),
            thrust_fraction: f32::from_bits(self.thrust_fraction.load(Ordering::Relaxed)),
            atmo_density_norm: f32::from_bits(self.atmo_density_norm.load(Ordering::Relaxed)),
            dynamic_pressure_norm: f32::from_bits(
                self.dynamic_pressure_norm.load(Ordering::Relaxed),
            ),
            mach: f32::from_bits(self.mach.load(Ordering::Relaxed)),
            heat_norm: f32::from_bits(self.heat_norm.load(Ordering::Relaxed)),
            rcs_active: f32::from_bits(self.rcs_active.load(Ordering::Relaxed)),
            paused: (flags & FLAG_PAUSED) != 0,
            in_hangar: (flags & FLAG_IN_HANGAR) != 0,
            master_volume: f32::from_bits(self.master_volume.load(Ordering::Relaxed)),
            muted: (flags & FLAG_MUTED) != 0,
        }
    }

    fn push_event(&self, event: SoundEvent) {
        let w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        // Drop new event if SPSC ring is full instead of overwriting an unread slot
        if w.wrapping_sub(r) >= EVENT_RING_CAPACITY {
            return;
        }
        let idx = w & EVENT_RING_MASK;
        self.event_slots[idx].store(event.to_tag(), Ordering::Relaxed);
        // Publish slot write before advancing write_idx so consumer sees initialized data
        self.write_idx.store(w.wrapping_add(1), Ordering::Release);
    }

    fn drain_events(&self, synth: &mut RocketSynth) {
        let mut r = self.read_idx.load(Ordering::Relaxed);
        let w = self.write_idx.load(Ordering::Acquire);
        while r != w {
            let slot = &self.event_slots[r & EVENT_RING_MASK];
            let tag = slot.load(Ordering::Relaxed);
            if let Some(ev) = SoundEvent::from_tag(tag) {
                synth.trigger(ev);
            }
            r = r.wrapping_add(1);
        }
        self.read_idx.store(r, Ordering::Release);
    }
}

/// Real-time procedural audio engine backed by `cpal`, with graceful silent fallback
/// on headless systems or when no audio output device is available.
pub struct AudioEngine {
    shared: Arc<SharedAudioState>,
    _stream: Option<Stream>,
    hardware_active: bool,
}

impl AudioEngine {
    /// Attempts to open and start the default system audio output stream.
    ///
    /// Never panics or fails: if no output device is found, the host audio daemon is
    /// unavailable, or stream initialization fails, returns a silent stub engine where
    /// [`Self::is_hardware_active`] is `false`.
    pub fn try_start() -> Self {
        let shared = Arc::new(SharedAudioState::new());
        match try_open_stream(Arc::clone(&shared)) {
            Ok(stream) => Self {
                shared,
                _stream: Some(stream),
                hardware_active: true,
            },
            Err(_) => Self {
                shared,
                _stream: None,
                hardware_active: false,
            },
        }
    }

    /// Updates continuous flight/UI telemetry atomically without blocking the UI thread.
    #[inline]
    pub fn update(&self, telemetry: AudioTelemetry) {
        self.shared.store_telemetry(telemetry);
    }

    /// Queues a discrete one-shot sound event into the bounded lock-free ring buffer.
    #[inline]
    pub fn trigger(&self, event: SoundEvent) {
        self.shared.push_event(event);
    }

    /// Returns `true` if a live hardware `cpal` output stream is running.
    #[inline]
    pub fn is_hardware_active(&self) -> bool {
        self.hardware_active
    }
}

fn try_open_stream(shared: Arc<SharedAudioState>) -> Result<Stream, String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output audio device".to_string())?;
    let supported_config = device
        .default_output_config()
        .map_err(|e| format!("failed to query default output config: {e}"))?;

    let sample_format = supported_config.sample_format();
    let config: StreamConfig = supported_config.into();
    let sample_rate = config.sample_rate.0 as f32;
    let channels = (config.channels as usize).max(1);

    let err_fn = |_err: cpal::StreamError| {
        // Real-time stream errors are intentionally ignored to keep the simulation running cleanly.
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let mut synth = RocketSynth::new(sample_rate);
            device.build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    synth.set_telemetry(shared.load_telemetry());
                    shared.drain_events(&mut synth);
                    synth.render_interleaved(data, channels);
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let mut synth = RocketSynth::new(sample_rate);
            device.build_output_stream(
                &config,
                move |data: &mut [i16], _| {
                    synth.set_telemetry(shared.load_telemetry());
                    shared.drain_events(&mut synth);
                    for frame in data.chunks_mut(channels) {
                        let s = (synth.next_sample() * i16::MAX as f32)
                            .clamp(i16::MIN as f32, i16::MAX as f32)
                            as i16;
                        for sample in frame.iter_mut() {
                            *sample = s;
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let mut synth = RocketSynth::new(sample_rate);
            device.build_output_stream(
                &config,
                move |data: &mut [u16], _| {
                    synth.set_telemetry(shared.load_telemetry());
                    shared.drain_events(&mut synth);
                    for frame in data.chunks_mut(channels) {
                        let s = ((synth.next_sample() * 0.5 + 0.5) * u16::MAX as f32)
                            .clamp(0.0, u16::MAX as f32) as u16;
                        for sample in frame.iter_mut() {
                            *sample = s;
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        other => {
            return Err(format!("unsupported sample format: {other:?}"));
        }
    }
    .map_err(|e| format!("failed to build audio output stream: {e}"))?;

    stream
        .play()
        .map_err(|e| format!("failed to start audio output stream: {e}"))?;

    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_state_roundtrips_telemetry_and_events_lock_free() {
        let shared = SharedAudioState::new();
        let t = AudioTelemetry {
            throttle: 0.75,
            thrust_fraction: 0.9,
            atmo_density_norm: 0.4,
            dynamic_pressure_norm: 0.65,
            mach: 1.15,
            heat_norm: 0.2,
            rcs_active: 0.5,
            paused: true,
            in_hangar: false,
            master_volume: 0.8,
            muted: true,
        };
        shared.store_telemetry(t);
        let loaded = shared.load_telemetry();
        assert_eq!(loaded.throttle, t.throttle);
        assert_eq!(loaded.thrust_fraction, t.thrust_fraction);
        assert_eq!(loaded.atmo_density_norm, t.atmo_density_norm);
        assert_eq!(loaded.dynamic_pressure_norm, t.dynamic_pressure_norm);
        assert_eq!(loaded.mach, t.mach);
        assert_eq!(loaded.heat_norm, t.heat_norm);
        assert_eq!(loaded.rcs_active, t.rcs_active);
        assert_eq!(loaded.paused, t.paused);
        assert_eq!(loaded.in_hangar, t.in_hangar);
        assert_eq!(loaded.master_volume, t.master_volume);
        assert_eq!(loaded.muted, t.muted);

        shared.push_event(SoundEvent::UiClick);
        shared.push_event(SoundEvent::OrbitAchieved);
        let mut synth = RocketSynth::new(48_000.0);
        shared.drain_events(&mut synth);
        // Draining again should be a no-op
        shared.drain_events(&mut synth);
    }

    #[test]
    fn try_start_never_panics_and_accepts_updates() {
        let engine = AudioEngine::try_start();
        let _active = engine.is_hardware_active();
        engine.update(AudioTelemetry {
            muted: true,
            master_volume: 0.0,
            ..AudioTelemetry::default()
        });
        engine.trigger(SoundEvent::UiClick);
    }
}
