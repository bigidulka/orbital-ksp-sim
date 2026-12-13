use crate::atmosphere::AtmoSample;
use crate::STEFAN_BOLTZMANN;
use glam::DVec3;

/// Summary of aerodynamic flight conditions for HUD telemetry & aeroheating.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AeroState {
    pub dynamic_pressure_pa: f64,
    pub mach: f64,
    pub aoa_rad: f64,
    pub heat_flux_w_m2: f64,
    pub max_part_temp_k: f64,
    pub max_q_pa: f64,
}

/// Net aerodynamic force (world frame) and torque (body frame) produced on the craft.
#[derive(Debug, Clone, Copy, Default)]
pub struct AeroForces {
    pub force_world: DVec3,
    pub torque_body: DVec3,
    pub dynamic_pressure_pa: f64,
    pub mach: f64,
    pub aoa_rad: f64,
    pub heat_flux_w_m2: f64,
}

/// Realistic transonic drag multiplier C_d(Mach) modulated by nose wave-drag form factor:
/// - `wave_drag_factor` ~ 0.65..0.85 for sleek nosecones/fairings/conical pods, ~1.45+ for blunt flat tank tops.
/// - Subsonic (M < 0.75): ~1.0
/// - Transonic wave drag peak near M = 1.05..1.10
/// - Supersonic decay settling smoothly at high Mach
#[inline]
pub fn transonic_drag_multiplier_with_form(mach: f64, wave_drag_factor: f64) -> f64 {
    let wf = wave_drag_factor.clamp(0.45, 2.2);
    if mach < 0.75 {
        1.0
    } else if mach < 1.10 {
        let x = (mach - 0.75) / 0.35;
        let smooth = x * x * (3.0 - 2.0 * x);
        1.0 + (1.15 * wf) * smooth
    } else if mach < 2.5 {
        let x = (mach - 1.10) / 1.40;
        let smooth = x * x * (3.0 - 2.0 * x);
        let peak = 1.0 + 1.15 * wf;
        let sup = 1.0 + 0.30 * wf;
        peak - (peak - sup) * smooth
    } else {
        let sup = 1.0 + 0.30 * wf;
        let decay = 0.12 * wf;
        sup - decay * (1.0 - (-(mach - 2.5) * 0.4).exp())
    }
}

/// Realistic transonic drag multiplier C_d(Mach) with nominal form factor (1.0):
/// - Subsonic (M < 0.8): ~1.0
/// - Transonic wave drag peak near M = 1.05 (~2.15×)
/// - Supersonic decay settling around ~1.25× at high Mach
#[inline]
pub fn transonic_drag_multiplier(mach: f64) -> f64 {
    transonic_drag_multiplier_with_form(mach, 1.0)
}

/// Sutton-Graves convective stagnation-point heat flux (W/m^2):
/// `q_dot = k_sg * sqrt(rho / R_nose) * v^3` (Earth/N2-O2 constant ~ 1.7415e-4).
#[inline]
pub fn sutton_graves_heat_flux(rho: f64, nose_radius_m: f64, airspeed_m_s: f64) -> f64 {
    if rho <= 1e-12 || airspeed_m_s < 50.0 {
        return 0.0;
    }
    const K_SG: f64 = 1.7415e-4;
    let rn = nose_radius_m.max(0.25);
    K_SG * (rho / rn).sqrt() * airspeed_m_s.powi(3)
}

/// Convective heat-flux threshold (W/m^2) above which phenolic heat-shield ablation begins.
pub const ABLATION_THRESHOLD_W_M2: f64 = 25_000.0;
/// Effective heat of ablation for phenolic-impregnated carbon ablator (J/kg, ~8 MJ/kg).
pub const ABLATOR_LATENT_HEAT_J_KG: f64 = 8_000_000.0;
/// Maximum fraction of incoming convective heat flux absorbed by active ablation.
pub const ABLATION_MAX_ABSORB_FRAC: f64 = 0.75;

/// Compute ablator mass consumption (kg) and absorbed heat flux (W/m^2) during high aeroheating.
/// Returns `(ablator_burned_kg, net_heat_flux_w_m2)`.
#[inline]
pub fn step_heatshield_ablation(
    ablator_kg: f64,
    incoming_flux_w_m2: f64,
    shield_area_m2: f64,
    dt: f64,
) -> (f64, f64) {
    if ablator_kg <= 1e-6 || incoming_flux_w_m2 <= ABLATION_THRESHOLD_W_M2 || shield_area_m2 <= 1e-6 || dt <= 0.0 {
        return (0.0, incoming_flux_w_m2);
    }
    let excess_flux = incoming_flux_w_m2 - ABLATION_THRESHOLD_W_M2;
    let target_absorbed_flux = (incoming_flux_w_m2 * ABLATION_MAX_ABSORB_FRAC).min(excess_flux + 0.55 * ABLATION_THRESHOLD_W_M2);
    let desired_energy_j = target_absorbed_flux * shield_area_m2 * dt;
    let max_energy_j = ablator_kg * ABLATOR_LATENT_HEAT_J_KG;
    let actual_energy_j = desired_energy_j.min(max_energy_j);
    let burned_kg = (actual_energy_j / ABLATOR_LATENT_HEAT_J_KG).min(ablator_kg);
    let absorbed_flux = actual_energy_j / (shield_area_m2 * dt);
    let net_flux = (incoming_flux_w_m2 - absorbed_flux).max(0.0);
    (burned_kg, net_flux)
}

/// Update a part's skin temperature under convective aeroheating & Stefan-Boltzmann radiative cooling.
#[inline]
pub fn step_part_temperature(
    temp_k: f64,
    ambient_temp_k: f64,
    heat_flux_w_m2: f64,
    emissivity: f64,
    thermal_mass_j_k: f64,
    exposed_area_m2: f64,
    dt: f64,
) -> f64 {
    let t_amb = ambient_temp_k.max(200.0);
    let q_rad = emissivity * STEFAN_BOLTZMANN * (temp_k.powi(4) - t_amb.powi(4));
    let q_net = (heat_flux_w_m2 - q_rad) * exposed_area_m2;
    let dtemp = (q_net / thermal_mass_j_k.max(2000.0)) * dt;
    (temp_k + dtemp).clamp(180.0, 6000.0)
}

/// Compute aerodynamic drag, lift, restoring stability torque (CoP vs CoM), and convective heating.
#[allow(clippy::too_many_arguments)]
pub fn compute_aero_forces(
    atmo: AtmoSample,
    vel_air_world: DVec3,
    rot_body_to_world: glam::DQuat,
    com_body: DVec3,
    cop_body: DVec3,
    effective_drag_area: f64,
    effective_lift_coeff: f64,
    parachute_drag_area: f64,
    nose_radius_m: f64,
    fin_control_torque_scale: f64,
    pilot_cmd_body: DVec3,
) -> AeroForces {
    compute_aero_forces_full(
        atmo,
        vel_air_world,
        rot_body_to_world,
        com_body,
        cop_body,
        effective_drag_area,
        1.0,
        effective_lift_coeff,
        parachute_drag_area,
        DVec3::new(0.0, 1.0, 0.0),
        nose_radius_m,
        fin_control_torque_scale,
        pilot_cmd_body,
    )
}

/// Full aerodynamic solver including nose wave-drag form factor and parachute pendulum restoring torque.
#[allow(clippy::too_many_arguments)]
pub fn compute_aero_forces_full(
    atmo: AtmoSample,
    vel_air_world: DVec3,
    rot_body_to_world: glam::DQuat,
    com_body: DVec3,
    cop_body: DVec3,
    effective_drag_area: f64,
    wave_drag_factor: f64,
    effective_lift_coeff: f64,
    parachute_drag_area: f64,
    parachute_anchor_body: DVec3,
    nose_radius_m: f64,
    fin_control_torque_scale: f64,
    pilot_cmd_body: DVec3,
) -> AeroForces {
    let speed_sq = vel_air_world.length_squared();
    if atmo.density_kg_m3 <= 1e-12 || speed_sq < 1e-6 {
        return AeroForces::default();
    }

    let speed = speed_sq.sqrt();
    let q = 0.5 * atmo.density_kg_m3 * speed_sq;
    let mach = if atmo.speed_of_sound_m_s > 1.0 {
        speed / atmo.speed_of_sound_m_s
    } else {
        0.0
    };

    let v_hat_world = vel_air_world / speed;
    let v_hat_body = rot_body_to_world.conjugate() * v_hat_world;
    // Rocket nose is +Y in body frame.
    let cos_aoa = v_hat_body.y.clamp(-1.0, 1.0);
    let aoa_rad = cos_aoa.acos();
    let sin_aoa = aoa_rad.sin();

    // Drag increases with transonic wave drag + crossflow drag at high AoA + deployed parachute.
    let cd_mach = transonic_drag_multiplier_with_form(mach, wave_drag_factor);
    let aoa_drag_factor = 1.0 + 3.2 * sin_aoa * sin_aoa;
    let body_drag_mag = q * effective_drag_area * cd_mach * aoa_drag_factor;
    let chute_drag_mag = q * parachute_drag_area;
    let drag_mag = body_drag_mag + chute_drag_mag;
    let drag_world = -v_hat_world * drag_mag;

    // Aerodynamic lift & lateral normal force in body frame (restoring when CoP is aft of CoM).
    let lateral_v_body = DVec3::new(v_hat_body.x, 0.0, v_hat_body.z);
    let lat_len = lateral_v_body.length();
    let (lift_body, aero_torque_body) = if lat_len > 1e-6 {
        let lat_dir = lateral_v_body / lat_len;
        // Normal force opposes lateral slip (proportional to sin(2*aoa) for slender bodies + fins)
        let cn = (effective_lift_coeff + 0.65) * (2.0 * aoa_rad).sin().clamp(-1.5, 1.5);
        let normal_force_mag = q * cn * effective_drag_area.max(0.5);
        let normal_force_body = -lat_dir * normal_force_mag;
        let lever = cop_body - com_body;
        let torque = lever.cross(normal_force_body);
        (normal_force_body, torque)
    } else {
        (DVec3::ZERO, DVec3::ZERO)
    };

    // Parachute canopy pendulum restoring torque: canopy drag pulls at `parachute_anchor_body`
    // (above CoM), aligning the capsule upright (+Y opposite velocity vector) under the chute!
    let chute_torque_body = if chute_drag_mag > 1.0 {
        let chute_force_body = -v_hat_body * chute_drag_mag;
        let chute_lever = parachute_anchor_body - com_body;
        // Ensure a minimum effective riser lever arm so even compact capsules right themselves smoothly.
        let eff_lever = if chute_lever.y.abs() < 0.5 {
            DVec3::new(chute_lever.x, 0.85, chute_lever.z)
        } else {
            chute_lever
        };
        eff_lever.cross(chute_force_body)
    } else {
        DVec3::ZERO
    };

    // Control fin deflection torque proportional to dynamic pressure (capped so high-Q stays smooth)
    let q_eff = q.min(45_000.0);
    let fin_ctrl_torque = pilot_cmd_body * (fin_control_torque_scale * q_eff);

    let force_world = drag_world + (rot_body_to_world * lift_body);
    let heat_flux_w_m2 = sutton_graves_heat_flux(atmo.density_kg_m3, nose_radius_m, speed);

    AeroForces {
        force_world,
        torque_body: aero_torque_body + chute_torque_body + fin_ctrl_torque,
        dynamic_pressure_pa: q,
        mach,
        aoa_rad,
        heat_flux_w_m2,
    }
}
