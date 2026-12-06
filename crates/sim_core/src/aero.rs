use crate::atmosphere::AtmoSample;
use crate::STEFAN_BOLTZMANN;
use glam::DVec3;

/// Summary of aerodynamic flight conditions for HUD telemetry & aeroheating.
#[derive(Debug, Clone, Copy, Default)]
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

/// Realistic transonic drag multiplier C_d(Mach):
/// - Subsonic (M < 0.8): ~1.0
/// - Transonic wave drag peak near M = 1.05 (~2.15×)
/// - Supersonic decay settling around ~1.25× at high Mach
#[inline]
pub fn transonic_drag_multiplier(mach: f64) -> f64 {
    if mach < 0.75 {
        1.0
    } else if mach < 1.10 {
        let x = (mach - 0.75) / 0.35;
        let smooth = x * x * (3.0 - 2.0 * x);
        1.0 + 1.15 * smooth
    } else if mach < 2.5 {
        let x = (mach - 1.10) / 1.40;
        let smooth = x * x * (3.0 - 2.0 * x);
        2.15 - 0.85 * smooth
    } else {
        1.30 - 0.12 * (1.0 - (-(mach - 2.5) * 0.4).exp())
    }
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
    let cd_mach = transonic_drag_multiplier(mach);
    let aoa_drag_factor = 1.0 + 3.2 * sin_aoa * sin_aoa;
    let total_drag_area = effective_drag_area * cd_mach * aoa_drag_factor + parachute_drag_area;
    let drag_mag = q * total_drag_area;
    let drag_world = -v_hat_world * drag_mag;

    // Aerodynamic lift & lateral normal force in body frame (restoring when CoP is aft of CoM).
    // Lateral airflow component in body XZ plane:
    let lateral_v_body = DVec3::new(v_hat_body.x, 0.0, v_hat_body.z);
    let lat_len = lateral_v_body.length();
    let (lift_body, aero_torque_body) = if lat_len > 1e-6 {
        let lat_dir = lateral_v_body / lat_len;
        // Normal force opposes lateral slip (proportional to sin(2*aoa) for slender bodies + fins)
        let cn = (effective_lift_coeff + 0.65) * (2.0 * aoa_rad).sin().clamp(-1.5, 1.5);
        let normal_force_mag = q * cn * effective_drag_area.max(0.5);
        // Force pushes nose/body opposite to lateral airflow velocity component
        let normal_force_body = -lat_dir * normal_force_mag;
        // Torque = (r_cop - r_com) × F_normal
        // When CoP is below CoM (r_cop.y < r_com.y), lateral velocity +X causes force -X at bottom,
        // creating torque around -Z that rotates nose (+Y) INTO the wind (+X) -> weathercock stability!
        let lever = cop_body - com_body;
        let torque = lever.cross(normal_force_body);
        (normal_force_body, torque)
    } else {
        (DVec3::ZERO, DVec3::ZERO)
    };

    // Control fin deflection torque proportional to dynamic pressure (capped so high-Q stays smooth)
    let q_eff = q.min(45_000.0);
    let fin_ctrl_torque = pilot_cmd_body * (fin_control_torque_scale * q_eff);

    let force_world = drag_world + (rot_body_to_world * lift_body);
    let heat_flux_w_m2 = sutton_graves_heat_flux(atmo.density_kg_m3, nose_radius_m, speed);

    AeroForces {
        force_world,
        torque_body: aero_torque_body + fin_ctrl_torque,
        dynamic_pressure_pa: q,
        mach,
        aoa_rad,
        heat_flux_w_m2,
    }
}
