//! Stateful Physics Particle Solver, Universal Surface/Lunar Impingement,
//! Prandtl-Glauert Vapor Skirt, Supersonic Mach Shock Cone & Prandtl-Meyer Plume Solver.
//! Fixed particle pool. Emission state grows only for larger engine clusters.

use crate::particles_gfx::{
    SoftParticle, PARTICLE_KIND_MACH_VAPOR, PARTICLE_KIND_SMOKE, PARTICLE_KIND_SPARK,
};
use glam::Vec3;
use std::f32::consts::TAU;

#[path = "exhaust_history.rs"]
mod exhaust_history;

pub const MAX_PARTICLES: usize = 1024;

#[derive(Debug, Clone, Copy)]
pub struct SimParticle {
    pub active: bool,
    pub ablation: bool,
    pub pos_local: Vec3,
    pub vel_local: Vec3,
    pub age_s: f32,
    pub max_age_s: f32,
    pub radius_m: f32,
    pub grow_rate: f32,
    pub temp_01: f32,
    pub cool_rate: f32,
    pub opacity: f32,
    pub color_rgb: [f32; 3],
    pub glow_rgb: [f32; 3],
    pub seed: f32,
    pub spin: f32,
    pub spin_rate: f32,
    pub drag_coeff: f32,
    pub buoyancy: f32,
    pub gravity_scale: f32,
    pub kind: f32,
    pub turbulence: f32,
}

impl Default for SimParticle {
    fn default() -> Self {
        Self {
            active: false, ablation: false, pos_local: Vec3::ZERO, vel_local: Vec3::ZERO,
            age_s: 0.0, max_age_s: 1.0, radius_m: 0.25, grow_rate: 0.0,
            temp_01: 0.0, cool_rate: 1.0, opacity: 0.0,
            color_rgb: [1.0, 1.0, 1.0], glow_rgb: [0.0, 0.0, 0.0],
            seed: 0.0, spin: 0.0, spin_rate: 0.0, drag_coeff: 0.0,
            buoyancy: 0.0, gravity_scale: 0.0, kind: PARTICLE_KIND_SMOKE, turbulence: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NozzleInput {
    pub nozzle_pos_local: Vec3,
    pub exhaust_dir_local: Vec3,
    pub nozzle_radius_m: f32,
    pub thrust_n: f32,
    pub throttle: f32,
    pub soot_density: f32,
    pub steam_ratio: f32,
    pub smoke_color_rgb: [f32; 3],
    pub plume_color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct SurfaceContext {
    pub surface_point_local: Vec3,
    pub surface_normal_local: Vec3,
    pub is_launchpad: bool,
    pub is_ocean: bool,
    pub pad_east_local: Vec3,
    pub pad_north_local: Vec3,
    pub atmo_density_kg_m3: f32,
    pub local_g_m_s2: f32,
    pub surface_color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlumeGasDynamics {
    pub expansion_ratio: f32,
    pub length_scale: f32,
    pub mach_diamond_count: usize,
    pub mach_diamond_spacing: f32,
    pub outer_alpha: f32,
}

#[derive(Debug, Clone)]
pub struct StatefulFxSolver {
    particles: Vec<SimParticle>,
    write_cursor: usize,
    rng_state: u64,
    nozzle_accum: Vec<f32>,
    impingement_accum: Vec<f32>,
    pub(crate) wake: exhaust_history::Wake,
    last_frame: Option<(u64, f64, glam::DVec3)>,
    frame_body: String,
    ablation_accum: f32,
    previous_air: Option<(u64, Vec3)>,
}

impl Default for StatefulFxSolver {
    fn default() -> Self { Self::new() }
}

impl StatefulFxSolver {
    pub fn new() -> Self {
        Self {
            particles: vec![SimParticle::default(); MAX_PARTICLES],
            write_cursor: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            nozzle_accum: Vec::with_capacity(16),
            impingement_accum: Vec::with_capacity(16),
            wake: Default::default(),
            last_frame: None,
            frame_body: String::new(),
            ablation_accum: 0.0,
            previous_air: None,
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        for p in &mut self.particles { p.active = false; }
        self.write_cursor = 0;
        self.nozzle_accum.clear();
        self.impingement_accum.clear();
        self.wake.clear();
        self.last_frame=None;
        self.ablation_accum = 0.0;
        self.previous_air = None;
    }

    // Wall time and simulation time differ under warp, pause, map view and stepping.
    pub fn flight_dt(&mut self, world: &sim_core::SimWorld, initial: f32) -> f32 {
        let t=world.mission_time_s;
        let id=world.universe.active_vessel_id;
        let pos=world.vessel.pos;
        let mut dt=initial;
        if let Some((old, before, start))=self.last_frame {
            let elapsed=t-before;
            if old!=id || self.frame_body!=world.body_id || !(0.0..=0.5).contains(&elapsed)
                || start.distance(pos) > 250.0+(world.vessel.vel.length()+200.)*elapsed {
                self.reset();
                dt=0.;
            } else {
                dt=elapsed as f32;
            }
        }
        if self.frame_body!=world.body_id { self.frame_body.clone_from(&world.body_id); }
        self.last_frame=Some((id,t,pos));
        dt
    }

    #[allow(dead_code)]
    pub fn active_count(&self) -> usize {
        self.particles.iter().filter(|p| p.active).count()
    }

    #[allow(dead_code)]
    pub fn particles(&self) -> &[SimParticle] { &self.particles }

    pub fn spawn(&mut self, mut p: SimParticle) {
        if !p.pos_local.is_finite() || !p.vel_local.is_finite()
            || !p.max_age_s.is_finite() || p.max_age_s <= 1e-4
        {
            return;
        }
        p.active = true;
        p.age_s = p.age_s.max(0.0);
        p.radius_m = p.radius_m.max(0.02);
        self.particles[self.write_cursor] = p;
        self.write_cursor = (self.write_cursor + 1) % MAX_PARTICLES;
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.rng_state = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.next_f32() }

    /// Step all particles with floating-origin inertia, quadratic aero drag, hot-gas buoyancy,
    /// gravity, diffusive sqrt(t) radius growth, and exponential cooling.
    pub fn step(
        &mut self, dt_s: f32, vessel_shift_local: Vec3, atmo_density_kg_m3: f32,
        local_up: Vec3, local_g_m_s2: f32, anim_time_s: f32,
    ) {
        if !dt_s.is_finite() || dt_s <= 0.0 { return; }
        let dt = dt_s.min(0.1);
        let shift = if vessel_shift_local.is_finite() { vessel_shift_local } else { Vec3::ZERO };
        let rho = if atmo_density_kg_m3.is_finite() { atmo_density_kg_m3.max(0.0) } else { 0.0 };
        let up = local_up.try_normalize().unwrap_or(Vec3::Y);
        let g = if local_g_m_s2.is_finite() { local_g_m_s2.max(0.0) } else { 0.0 };
        let t = if anim_time_s.is_finite() { anim_time_s } else { 0.0 };
        let turb_atmo = (rho / 1.225).sqrt().clamp(0.0, 1.5);
        let buoy_rho = rho.min(1.5);

        for p in &mut self.particles {
            if !p.active { continue; }
            p.age_s += dt;
            if p.age_s >= p.max_age_s || !p.pos_local.is_finite() || !p.vel_local.is_finite() {
                p.active = false;
                continue;
            }
            if p.ablation {
                // In the co-moving frame, drag accelerates the particle towards -v_air.
                let air=shift / dt;
                let rel=p.vel_local+air;
                p.vel_local=rel/(1.+dt*rho*p.drag_coeff*rel.length())-air;
            } else {
                p.pos_local -= shift;
            }
            let drag_k = if p.ablation {0.} else {p.drag_coeff.max(0.0) * rho};
            if drag_k > 0.0 {
                let speed = p.vel_local.length();
                if speed > 1e-4 { p.vel_local /= 1.0 + speed * drag_k * dt; }
            }
            let mut accel = up * (p.buoyancy * p.temp_01 * buoy_rho) - up * (g * p.gravity_scale);
            if p.turbulence > 0.0 && turb_atmo > 1e-4 {
                let ph = p.seed * 0.37 + t * 1.45;
                accel += Vec3::new(
                    (ph + p.pos_local.y * 0.14).sin(),
                    (ph * 0.73 + p.pos_local.z * 0.11).cos() * 0.5,
                    (ph * 1.19 + p.pos_local.x * 0.14).cos(),
                ) * (p.turbulence * turb_atmo);
            }
            p.vel_local += accel * dt;
            p.pos_local += p.vel_local * dt;
            p.radius_m = (p.radius_m + p.grow_rate * dt / (1.0 + p.age_s * 0.8)).max(0.02);
            p.temp_01 = (p.temp_01 * (-p.cool_rate.max(0.0) * dt).exp()).clamp(0.0, 4.0);
            p.spin += p.spin_rate * dt;
        }
    }

    /// Export active particles into GPU `SoftParticle` (8% fade-in, 35% fade-out, HDR fire glow).
    pub fn append_to_soft_particles(&self, out: &mut Vec<SoftParticle>) {
        for p in &self.particles {
            if !p.active { continue; }
            let u = (p.age_s / p.max_age_s.max(1e-4)).clamp(0.0, 1.0);
            // The smoke shader already supplies the lifetime envelope.
            let alpha = if p.kind == PARTICLE_KIND_SMOKE { p.opacity }
                else { p.opacity * smoothstep(0.0, 0.08, u) * (1.0 - smoothstep(0.65, 1.0, u)) }
                .clamp(0.0, 1.0);
            if alpha < 0.004 { continue; }
            let softness = if (p.kind - PARTICLE_KIND_SPARK).abs() < 0.25 { 0.35 }
                else if (p.kind - PARTICLE_KIND_MACH_VAPOR).abs() < 0.25 { 0.95 }
                else { (0.85 + 0.55 * u).clamp(0.45, 1.85) };
            let heat = p.temp_01.max(0.0);
            out.push(SoftParticle {
                pos: p.pos_local.to_array(),
                radius: p.radius_m,
                color: [p.color_rgb[0], p.color_rgb[1], p.color_rgb[2], alpha],
                glow_color: [p.glow_rgb[0] * heat, p.glow_rgb[1] * heat, p.glow_rgb[2] * heat, p.spin],
                params: [p.seed, u, softness, p.kind],
            });
        }
    }

    // One source per active engine block. Stagger equal emitters to avoid
    // synchronous puffs, and never alias sources in large custom builds.
    fn prepare_sources(accum: &mut Vec<f32>, count: usize) {
        if accum.len() != count {
            accum.clear();
            accum.extend((0..count).map(|i| (i as f32 * 0.618_034).fract()));
        }
    }

    /// Soot and condensation close to the engine in the atmosphere.
    pub fn emit_nozzle_trails(
        &mut self, nozzles: &[NozzleInput], vessel_vel_local: Vec3,
        atmo_density_kg_m3: f32, altitude_m: f32, dt_s: f32,
    ) {
        if !dt_s.is_finite() || dt_s <= 0.0 || nozzles.is_empty() { return; }
        let dt = dt_s.min(0.1);
        let rho = if atmo_density_kg_m3.is_finite() { atmo_density_kg_m3.max(0.0) } else { 0.0 };
        let alt = if altitude_m.is_finite() { altitude_m.max(0.0) } else { 0.0 };
        let v_ship = if vessel_vel_local.is_finite() { vessel_vel_local } else { Vec3::ZERO };
        if rho <= 0.0 { return; }
        Self::prepare_sources(&mut self.nozzle_accum, nozzles.len());
        let cap = (18 / nozzles.len().max(1)).max(2);
        let budget = (6. / nozzles.len() as f32).sqrt().min(1.);

        for (bin, noz) in nozzles.iter().enumerate() {
            if !noz.thrust_n.is_finite() || !noz.throttle.is_finite()
                || noz.thrust_n <= 500.0 || noz.throttle <= 0.01 { continue; }
            let Some(dir) = noz.exhaust_dir_local.try_normalize() else { continue };
            let (soot, steam, r_noz) = (noz.soot_density.clamp(0.0, 1.0), noz.steam_ratio.clamp(0.0, 1.0), noz.nozzle_radius_m.clamp(0.10, 4.0));
            let soot_alt = if soot >= 0.70 { 1.0 - smoothstep(26_000.0, 35_500.0, alt) }
                else if soot >= 0.18 { 1.0 - smoothstep(13_500.0, 18_500.0, alt) }
                else { 0.0 };
            let steam_env = steam * smoothstep(0.002, 0.16, rho) * (1.0 - smoothstep(18_000., 34_000., alt));
            let soot_env = soot * soot_alt * (0.28 + 0.72 * smoothstep(0.004, 0.35, rho));
            let strength = (soot_env * 1.15 + steam_env * 0.48).clamp(0.0, 1.2);
            if strength <= 0.04 { continue; }

            let t_scale = (noz.thrust_n / 350_000.0).sqrt().clamp(0.35, 2.2);
            let amount = (42. + 16.*soot + 38.*steam_env) * strength * budget * noz.throttle.clamp(0.15, 1.0) * dt;
            self.nozzle_accum[bin] += amount;
            let count = (self.nozzle_accum[bin].floor() as usize).min(cap);
            self.nozzle_accum[bin] = (self.nozzle_accum[bin] - count as f32).clamp(0.0, 4.0);
            if count == 0 { continue; }

            let (_, side_a, side_b) = orthonormal_basis(dir, Vec3::X, Vec3::Z);
            let is_srb = smoothstep(0.60, 0.90, soot);
            let is_rp1 = smoothstep(0.15, 0.45, soot) * (1.0 - is_srb);
            let glow_k = 0.75 + 1.55 * is_srb + 0.80 * is_rp1;
            let glow_rgb = [noz.plume_color_rgb[0] * glow_k, noz.plume_color_rgb[1] * glow_k * 0.82, noz.plume_color_rgb[2] * glow_k * 0.65];

            for _ in 0..count {
                let th = self.range_f32(0.0, TAU);
                let rad = side_a * th.cos() + side_b * th.sin();
                let max_age = if is_srb > 0.5 { self.range_f32(4.5, 7.5) }
                    else if is_rp1 > 0.35 { self.range_f32(2.4, 4.2) }
                    else { self.range_f32(1.1, 2.2) };
                let p = SimParticle {
                    pos_local: noz.nozzle_pos_local + dir * (r_noz * self.range_f32(4.0, 9.0)) + rad * (r_noz * self.range_f32(0.15, 0.75)),
                    vel_local: v_ship * 0.20 + dir * (self.range_f32(24.0, 52.0) * (0.65 + 0.35 * t_scale)) + rad * (r_noz * self.range_f32(1.5, 5.5)),
                    max_age_s: max_age,
                    radius_m: r_noz * self.range_f32(1.55, 2.65) * (0.78 + 0.35 * is_srb),
                    grow_rate: r_noz * self.range_f32(2.4, 4.9) * (0.65 + 0.65 * soot + 0.30 * steam_env),
                    temp_01: 0.45 + 0.85 * is_srb + 0.45 * is_rp1,
                    cool_rate: self.range_f32(1.6, 2.8) - 0.5 * is_srb,
                    opacity: ((0.25 + 0.50 * soot + 0.34 * steam_env) * strength.min(1.0)).clamp(0.016, 0.84),
                    color_rgb: noz.smoke_color_rgb, glow_rgb,
                    seed: self.range_f32(1.0, 999.0), spin: self.range_f32(0.0, TAU), spin_rate: self.range_f32(-1.3, 1.3),
                    drag_coeff: self.range_f32(0.08, 0.16),
                    buoyancy: self.range_f32(1.4, 3.4) * (0.5 + 0.5 * soot + 0.3 * steam),
                    turbulence: self.range_f32(1.4, 3.6) * (0.6 + 0.6 * soot),
                    ..SimParticle::default()
                };
                self.spawn(p);
            }
        }
    }

    /// Universal surface impingement: launchpad flame-trench steam+sparks, ocean sea-spray,
    /// atmospheric radial terrain dust ring, or airless ballistic lunar regolith streaks.
    pub fn emit_surface_impingement(&mut self, nozzles: &[NozzleInput], ctx: &SurfaceContext, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 || nozzles.is_empty() { return; }
        let dt = dt_s.min(0.1);
        let rho = if ctx.atmo_density_kg_m3.is_finite() { ctx.atmo_density_kg_m3.max(0.0) } else { 0.0 };
        let (up, east, north) = orthonormal_basis(ctx.surface_normal_local, ctx.pad_east_local, ctx.pad_north_local);
        let cap = (22 / nozzles.len().max(1)).max(3);

        Self::prepare_sources(&mut self.impingement_accum, nozzles.len());
        for (bin, noz) in nozzles.iter().enumerate() {
            if !noz.thrust_n.is_finite() || !noz.throttle.is_finite()
                || noz.thrust_n <= 800.0 || noz.throttle <= 0.01 { continue; }
            let Some(dir) = noz.exhaust_dir_local.try_normalize() else { continue };
            let denom = dir.dot(up);
            if denom >= -0.05 { continue; }
            let hit_dist = (ctx.surface_point_local - noz.nozzle_pos_local).dot(up) / denom;
            let max_reach = (18.0 + 45.0 * (noz.thrust_n / 500_000.0).sqrt()).clamp(18.0, 165.0);
            if !(0.0..max_reach).contains(&hit_dist) { continue; }

            let hit_pos = noz.nozzle_pos_local + dir * hit_dist;
            let prox = (1.0 - hit_dist / max_reach).clamp(0.0, 1.0);
            let prox_s = prox * prox * (3.0 - 2.0 * prox);
            if prox_s <= 0.01 { continue; }

            let t_scale = (noz.thrust_n / 500_000.0).sqrt().clamp(0.28, 2.2);
            let steam = noz.steam_ratio.clamp(0.0, 1.0);
            let budget = if ctx.is_launchpad { (3./nozzles.len() as f32).sqrt().min(1.) } else {1.};
            self.impingement_accum[bin] += (24.0 + 36.0 * t_scale) * prox_s * (0.55 + 0.45 * steam) * dt * budget;
            let count = (self.impingement_accum[bin].floor() as usize).min(cap);
            self.impingement_accum[bin] = (self.impingement_accum[bin] - count as f32).clamp(0.0, 6.0);
            if count == 0 { continue; }

            if rho <= 0.005 {
                let g_eff = ctx.local_g_m_s2.max(0.2);
                for _ in 0..count {
                    let az = self.range_f32(0.0, TAU);
                    let rad = east * az.cos() + north * az.sin();
                    let elev = self.range_f32(4.0, 16.0).to_radians();
                    let speed = self.range_f32(18.0, 65.0) * (0.45 + 0.55 * prox_s) * t_scale.clamp(0.45, 1.55);
                    let tint = self.range_f32(0.85, 1.15);
                    let streak = self.next_f32() < 0.55;
                    let flight_t = (2.0 * (speed * elev.sin()) / g_eff).clamp(0.45, 3.2);
                    let p = SimParticle {
                        pos_local: hit_pos + rad * (self.range_f32(0.4, 2.2) * (0.6 + 0.4 * noz.nozzle_radius_m)) + up * self.range_f32(0.05, 0.35),
                        vel_local: (rad * elev.cos() + up * elev.sin()) * speed,
                        max_age_s: flight_t * self.range_f32(0.75, 1.15),
                        radius_m: if streak { self.range_f32(0.12, 0.32) } else { self.range_f32(0.30, 0.72) },
                        grow_rate: if streak { 0.02 } else { 0.14 },
                        opacity: (if streak { 0.65 } else { 0.32 }) * prox_s,
                        color_rgb: [(ctx.surface_color_rgb[0] * tint).clamp(0.15, 1.0), (ctx.surface_color_rgb[1] * tint).clamp(0.15, 1.0), (ctx.surface_color_rgb[2] * tint).clamp(0.15, 1.0)],
                        seed: self.range_f32(1.0, 999.0), spin: az, gravity_scale: 1.0,
                        kind: if streak { PARTICLE_KIND_SPARK } else { PARTICLE_KIND_SMOKE },
                        ..SimParticle::default()
                    };
                    self.spawn(p);
                }
            } else if ctx.is_launchpad {
                let steam_s = 0.65 + 0.55 * steam;
                for _ in 0..count {
                    let side = if self.next_f32() < 0.5 { 1.0 } else { -1.0 };
                    let p = if self.next_f32() < 0.24 {
                        let hdr = self.range_f32(3.2, 5.2) * prox_s;
                        SimParticle {
                            pos_local: hit_pos + east * (side * self.range_f32(0.6, 2.4)) + up * 0.35,
                            vel_local: east * (side * self.range_f32(26.0, 56.0) * t_scale * (0.5 + 0.5 * prox_s))
                                + north * (self.range_f32(-9.0, 9.0) * t_scale) + up * (self.range_f32(6.0, 16.0) * t_scale),
                            max_age_s: self.range_f32(0.45, 1.05),
                            radius_m: self.range_f32(0.16, 0.38) * (0.7 + 0.3 * t_scale), grow_rate: -0.05,
                            temp_01: 1.0, cool_rate: self.range_f32(1.4, 2.4), opacity: (0.92 * prox_s).clamp(0.1, 1.0),
                            color_rgb: [hdr * 1.15, hdr * 0.68, hdr * 0.18], glow_rgb: [hdr * 1.4, hdr * 0.82, hdr * 0.25],
                            seed: self.range_f32(1.0, 999.0), spin: self.range_f32(0.2, 0.9) * side, spin_rate: self.range_f32(-1.5, 1.5),
                            drag_coeff: 0.015, gravity_scale: 0.9, kind: PARTICLE_KIND_SPARK, turbulence: 0.4,
                            ..SimParticle::default()
                        }
                    } else {
                        let cross = self.next_f32() < 0.22;
                        let dir_h = if cross { (north * side + east * self.range_f32(-0.35, 0.35)).normalize_or(north) }
                            else { (east * side + north * self.range_f32(-0.22, 0.22)).normalize_or(east) };
                        let jet_v = (if cross { self.range_f32(12.0, 26.0) } else { self.range_f32(24.0, 52.0) }) * t_scale * (0.45 + 0.55 * prox_s);
                        SimParticle {
                            pos_local: hit_pos + dir_h * self.range_f32(0.8, 3.0) + up * self.range_f32(0.2, 1.1),
                            vel_local: dir_h * jet_v + up * (self.range_f32(1.5, 6.5) * t_scale),
                            max_age_s: self.range_f32(4.2, 6.9) * (0.7 + 0.3 * prox_s),
                            radius_m: self.range_f32(1.6, 3.0) * t_scale * steam_s,
                            grow_rate: self.range_f32(2.4, 4.6) * t_scale * steam_s,
                            temp_01: 0.48 + 0.46 * prox_s, cool_rate: self.range_f32(1.7, 2.8),
                            opacity: (0.58 + 0.24 * steam) * prox_s,
                            color_rgb: [0.528 + noz.smoke_color_rgb[0] * 0.45, 0.517 + noz.smoke_color_rgb[1] * 0.45, 0.495 + noz.smoke_color_rgb[2] * 0.45],
                            glow_rgb: [2.4 * noz.plume_color_rgb[0].max(0.75), 1.25 * noz.plume_color_rgb[1].max(0.45), 0.34 * noz.plume_color_rgb[2].max(0.18)],
                            seed: self.range_f32(1.0, 999.0), spin: self.range_f32(0.0, TAU), spin_rate: self.range_f32(-1.4, 1.4),
                            drag_coeff: self.range_f32(0.022, 0.067), buoyancy: self.range_f32(3.2, 6.2) * steam_s,
                            turbulence: self.range_f32(2.2, 4.4), ..SimParticle::default()
                        }
                    };
                    self.spawn(p);
                }
            } else {
                let ocean = ctx.is_ocean;
                let col = if ocean { [0.92, 0.97, 1.02] } else {
                    [ctx.surface_color_rgb[0] * 0.68 + noz.smoke_color_rgb[0] * 0.32,
                     ctx.surface_color_rgb[1] * 0.68 + noz.smoke_color_rgb[1] * 0.32,
                     ctx.surface_color_rgb[2] * 0.68 + noz.smoke_color_rgb[2] * 0.32]
                };
                let glow_rgb = if ocean { [0.35, 0.45, 0.55] }
                    else { [1.6 * noz.plume_color_rgb[0], 0.85 * noz.plume_color_rgb[1], 0.25 * noz.plume_color_rgb[2]] };
                for _ in 0..count {
                    let az = self.range_f32(0.0, TAU);
                    let rad = east * az.cos() + north * az.sin();
                    let speed = (if ocean { self.range_f32(14.0, 38.0) } else { self.range_f32(18.0, 44.0) }) * t_scale * (0.45 + 0.55 * prox_s);
                    let p = SimParticle {
                        pos_local: hit_pos + rad * self.range_f32(0.7, 2.8) + up * 0.38,
                        vel_local: rad * speed + up * ((if ocean { self.range_f32(4.0, 12.0) } else { self.range_f32(2.5, 8.5) }) * t_scale),
                        max_age_s: if ocean { self.range_f32(2.2, 4.2) } else { self.range_f32(2.4, 4.6) },
                        radius_m: (if ocean { self.range_f32(1.4, 2.8) } else { self.range_f32(1.2, 2.4) }) * t_scale,
                        grow_rate: self.range_f32(2.0, 3.9) * t_scale,
                        temp_01: (if ocean { 0.25 } else { 0.65 }) * prox_s,
                        cool_rate: if ocean { 2.5 } else { self.range_f32(1.8, 2.8) },
                        opacity: ((if ocean { 0.52 } else { 0.62 }) * prox_s).clamp(0.06, 0.78),
                        color_rgb: col, glow_rgb,
                        seed: self.range_f32(1.0, 999.0), spin: self.range_f32(0.0, TAU), spin_rate: self.range_f32(-1.5, 1.5),
                        drag_coeff: self.range_f32(0.09, 0.16), buoyancy: self.range_f32(1.5, 3.6),
                        gravity_scale: if ocean { 0.18 } else { 0.12 }, turbulence: self.range_f32(1.8, 4.0),
                        ..SimParticle::default()
                    };
                    self.spawn(p);
                }
            }
        }
    }

    /// Short memory for the direction of older parcels of gas. A change of
    /// active vessel or a transition to space invalidates the history.
    pub fn advect_wind(&mut self, w: Vec3, id: u64, in_air: bool, dt: f32) -> Vec3 {
        if self.previous_air.is_some_and(|(v,_)| v!=id) { self.reset(); }
        if !in_air {
            self.previous_air=None;
            for p in &mut self.particles {if p.ablation {p.active=false;}}
            return w;
        }
        let old=self.previous_air.map_or(w,|(_,dir)|dir);
        let dt=if dt.is_finite(){dt}else{0.};
        let lag=old.lerp(w,1.-(-dt.clamp(0.,0.15)/0.08).exp()).normalize_or(w);
        self.previous_air=Some((id,lag));
        lag
    }

    /// Embers start at exposed points of the mesh, travelling with the craft
    /// until decelerated by the surrounding air. They are stored in the ship frame.
    pub fn emit_surface_sparks(&mut self, edge: &[(Vec3,Vec3)], rate: f32, air: Vec3, dt_s:f32) {
        if dt_s<=0. || !dt_s.is_finite() || edge.is_empty() || !rate.is_finite() || rate<=1e-5 {return;}
        let Some(v_air_hat)=air.try_normalize() else {return;};
        self.ablation_accum+=(180.*rate.sqrt()).min(250.)*dt_s.min(0.1);
        let count=(self.ablation_accum.floor() as usize).min(16);
        self.ablation_accum=(self.ablation_accum-count as f32).clamp(0.,4.);
        for _ in 0..count {
            let i=(self.next_f32()*edge.len() as f32) as usize;
            let (origin,rad)=edge[i.min(edge.len()-1)];
            let az=self.range_f32(0.,TAU);
            let rf = self.next_f32().sqrt();
            let hdr = self.range_f32(2.8, 5.2);
            let p = SimParticle {
                pos_local: origin, ablation: true,
                vel_local: -v_air_hat * self.range_f32(38.0, 115.0) + rad * (self.range_f32(6.0, 24.0) * (0.4 + 0.6 * rf)),
                max_age_s: self.range_f32(0.22, 0.62),
                radius_m: self.range_f32(0.026, 0.065), grow_rate: -0.04,
                temp_01: 1.0, cool_rate: self.range_f32(1.5, 2.8), opacity: self.range_f32(0.75, 1.0),
                color_rgb: [hdr * 1.12, hdr * 0.78, hdr * 0.34], glow_rgb: [hdr * 1.35, hdr * 0.85, hdr * 0.30],
                seed: self.range_f32(1.0, 999.0), spin: az, spin_rate: self.range_f32(-2.0, 2.0),
                drag_coeff: 0.008, kind: PARTICLE_KIND_SPARK, turbulence: 1.8, ..SimParticle::default()
            };
            self.spawn(p);
        }
    }
}

/// Transonic disk (`74°..87°`) smoothly tapering into exact Mach angle `arcsin(1 / M)` for `M >= 1.02`.
pub fn mach_cone_half_angle_rad(mach: f32) -> f32 {
    if !mach.is_finite() || mach <= 0.88 { return 87.0_f32.to_radians(); }
    if mach >= 1.02 { return (1.0 / mach).clamp(-1.0, 1.0).asin(); }
    let disk_rad = 87.0_f32.to_radians();
    disk_rad + ((1.0_f32 / 1.02).asin() - disk_rad) * smoothstep(0.88, 1.02, mach)
}

/// Physical Prandtl-Meyer exhaust plume gas-dynamics from real pressure ratio `p_e / p_amb`.
pub fn compute_plume_expansion(
    nozzle_exit_pressure_pa: f64, ambient_pressure_pa: f64, nozzle_radius_m: f32, thrust_n: f32,
) -> PlumeGasDynamics {
    let p_e = if nozzle_exit_pressure_pa.is_finite() { nozzle_exit_pressure_pa.max(1_000.0) } else { 85_000.0 };
    let p_amb = if ambient_pressure_pa.is_finite() { ambient_pressure_pa.max(0.0) } else { 0.0 };
    let r_noz = if nozzle_radius_m.is_finite() { nozzle_radius_m.clamp(0.08, 5.0) } else { 0.5 };
    let thrust = if thrust_n.is_finite() { thrust_n.max(0.0) } else { 0.0 };

    let p_ratio = (p_e / p_amb.max(5.0)).clamp(0.15, 25_000.0);
    let underexp = (p_ratio.max(1.0)).ln() as f32;
    let vac_frac = (underexp / 9.2).clamp(0.0, 1.0);
    let thrust_k = (thrust / 300_000.0).max(0.05).powf(0.12).clamp(0.75, 1.45);
    let overexp = if p_ratio < 1.0 { (0.84 + 0.16 * (p_ratio as f32).sqrt()).clamp(0.82, 1.0) } else { 1.0 };

    let mach_diamond_count = if p_amb <= 150.0 || p_ratio > 22.0 { 0 }
        else if p_ratio > 10.0 { 1 }
        else if p_ratio > 4.5 { 2 }
        else if p_ratio > 2.2 { 3 }
        else if p_ratio > 1.25 { 4 }
        else { 5 };

    PlumeGasDynamics {
        expansion_ratio: (overexp + 0.56 * underexp.powf(1.06)).clamp(0.82, 6.8),
        length_scale: ((0.92 + 0.24 * underexp) * thrust_k).clamp(0.70, 3.6),
        mach_diamond_count,
        mach_diamond_spacing: (r_noz * 1.95 * (p_ratio as f32).clamp(0.45, 6.0).powf(0.32)).clamp(0.25, 14.0),
        outer_alpha: (0.88 - 0.64 * vac_frac.powf(0.82)).clamp(0.20, 0.92),
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn orthonormal_basis(up_hint: Vec3, east_hint: Vec3, north_hint: Vec3) -> (Vec3, Vec3, Vec3) {
    let u = up_hint.try_normalize().unwrap_or(Vec3::Y);
    let e = (east_hint - u * east_hint.dot(u)).try_normalize().unwrap_or_else(|| {
        (if u.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).cross(u).normalize_or(Vec3::X)
    });
    let n = (north_hint - u * north_hint.dot(u) - e * north_hint.dot(e))
        .try_normalize().unwrap_or_else(|| u.cross(e).normalize_or(Vec3::Z));
    (u, e, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraps_cleanly_past_capacity_with_zero_growth() {
        let mut solver = StatefulFxSolver::new();
        let cap = solver.particles.capacity();
        assert_eq!(cap, MAX_PARTICLES);
        for i in 0..(MAX_PARTICLES + 350) {
            solver.spawn(SimParticle {
                pos_local: Vec3::new(i as f32, 0.0, 0.0), vel_local: Vec3::Y,
                max_age_s: 5.0, opacity: 0.7, ..SimParticle::default()
            });
        }
        assert_eq!((solver.particles.len(), solver.particles.capacity(), solver.active_count()), (MAX_PARTICLES, cap, MAX_PARTICLES));
        let mut out = Vec::new();
        solver.step(0.5, Vec3::ZERO, 1.225, Vec3::Y, 9.81, 1.0);
        solver.append_to_soft_particles(&mut out);
        assert_eq!(out.len(), MAX_PARTICLES);
        solver.reset();
        assert_eq!((solver.active_count(), solver.particles.capacity()), (0, cap));
    }

    #[test]
    fn dense_air_drag_decelerates_while_lunar_vacuum_regolith_is_ballistic() {
        let mut atmo = StatefulFxSolver::new();
        atmo.spawn(SimParticle {
            pos_local: Vec3::ZERO, vel_local: Vec3::new(40.0, 0.0, 0.0), max_age_s: 4.0,
            drag_coeff: 0.12, buoyancy: 2.0, temp_01: 1.0, ..SimParticle::default()
        });
        atmo.step(0.1, Vec3::ZERO, 1.225, Vec3::Y, 9.81, 0.0);
        assert!(atmo.particles()[0].vel_local.x < 30.0 && atmo.particles()[0].vel_local.y > 0.0);

        let mut moon = StatefulFxSolver::new();
        let noz = NozzleInput {
            nozzle_pos_local: Vec3::new(0.0, 6.0, 0.0), exhaust_dir_local: -Vec3::Y,
            nozzle_radius_m: 0.45, thrust_n: 80_000.0, throttle: 1.0,
            soot_density: 0.06, steam_ratio: 0.6,
            smoke_color_rgb: [0.9, 0.9, 0.95], plume_color_rgb: [0.5, 0.8, 1.0],
        };
        let lunar = SurfaceContext {
            surface_point_local: Vec3::ZERO, surface_normal_local: Vec3::Y,
            is_launchpad: false, is_ocean: false, pad_east_local: Vec3::X, pad_north_local: Vec3::Z,
            atmo_density_kg_m3: 0.0, local_g_m_s2: 1.62, surface_color_rgb: [0.55, 0.54, 0.52],
        };
        moon.emit_surface_impingement(&[noz], &lunar, 0.05);
        assert!(moon.active_count() > 0);
        let p0 = moon.particles()[0];
        assert_eq!((p0.drag_coeff, p0.buoyancy, p0.gravity_scale), (0.0, 0.0, 1.0));
        let horiz0 = p0.vel_local.x.hypot(p0.vel_local.z);
        assert!((3.9..=16.1).contains(&p0.vel_local.y.atan2(horiz0).to_degrees()));

        moon.step(0.1, Vec3::ZERO, 0.0, Vec3::Y, 1.62, 0.1);
        let p1 = moon.particles()[0];
        assert!((p1.vel_local.x.hypot(p1.vel_local.z) - horiz0).abs() < 1e-4);
        assert!(((p0.vel_local.y - p1.vel_local.y) - 0.162).abs() < 1e-3);
    }

    #[test]
    fn mach_angle_and_supersonic_shock_cone_match_exact_arcsin_inv_mach() {
        assert!((mach_cone_half_angle_rad(2.0).to_degrees() - 30.0).abs() < 1e-3);
        assert!((mach_cone_half_angle_rad(4.0) - (0.25_f32).asin()).abs() < 1e-5);
        assert!(mach_cone_half_angle_rad(0.90).to_degrees() > 80.0);

        // The contour geometry itself and the humidity cut-off are tested in scene::airflow.
    }

    #[test]
    fn prandtl_meyer_plume_expands_from_sea_level_to_vacuum() {
        let sl = compute_plume_expansion(85_000.0, 101_325.0, 0.65, 365_000.0);
        let vac = compute_plume_expansion(85_000.0, 0.0, 0.65, 365_000.0);
        assert!(sl.expansion_ratio < 1.25 && vac.expansion_ratio > 4.0);
        assert!(vac.length_scale > sl.length_scale * 1.8);
        assert!(sl.mach_diamond_count >= 4 && vac.mach_diamond_count == 0);
        assert!(sl.outer_alpha > vac.outer_alpha);
    }

    #[test]
    fn large_engine_arrays_have_separate_sources_and_no_vacuum_smoke() {
        let mut solver = StatefulFxSolver::new();
        let mut engines = [NozzleInput {
            nozzle_pos_local: Vec3::Y, exhaust_dir_local: -Vec3::Y,
            nozzle_radius_m: 0.52, thrust_n: 245_000.0, throttle: 1.0,
            soot_density: 0.95, steam_ratio: 0.85,
            smoke_color_rgb: [0.94, 0.91, 0.85], plume_color_rgb: [1.0, 0.74, 0.32],
        }; 96];
        solver.emit_nozzle_trails(&engines, Vec3::ZERO, 0., 0., 0.05);
        assert_eq!(solver.active_count(), 0);
        engines[0].thrust_n = 0.;
        solver.emit_nozzle_trails(&engines, Vec3::ZERO, 1., 0., 0.01);
        assert_eq!(solver.nozzle_accum.len(), engines.len());
        assert_eq!(solver.nozzle_accum[0], 0.);
        assert!(solver.nozzle_accum[64] > 0.);
        assert!(solver.active_count() > 0 && solver.active_count() < engines.len());
    }

    #[test]
    fn nozzle_trails_and_ablation_sparks_emit_physically() {
        let mut solver = StatefulFxSolver::new();
        let srb = NozzleInput {
            nozzle_pos_local: Vec3::new(0.0, -5.0, 0.0), exhaust_dir_local: -Vec3::Y,
            nozzle_radius_m: 0.52, thrust_n: 245_000.0, throttle: 1.0,
            soot_density: 0.95, steam_ratio: 0.85,
            smoke_color_rgb: [0.94, 0.91, 0.85], plume_color_rgb: [1.0, 0.74, 0.32],
        };
        solver.emit_nozzle_trails(&[srb], Vec3::new(0.0, 120.0, 0.0), 0.12, 22_000.0, 0.05);
        assert!(solver.active_count() > 0 && (4.5..=7.5).contains(&solver.particles()[0].max_age_s));

        solver.reset();
        let origin = Vec3::new(0.0,-1.0,0.0);
        solver.emit_surface_sparks(&[(origin,Vec3::X)],0.45,-Vec3::Y,0.05);
        assert_eq!(solver.particles()[0].pos_local,origin);
        assert!(solver.active_count() > 0);
        assert!(solver.particles()[0].vel_local.y > 0.0 && solver.particles()[0].kind == PARTICLE_KIND_SPARK);
    }
}
