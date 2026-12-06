use crate::R_UNIVERSAL;
use sim_data::AtmosphereDef;

/// Atmospheric state sampled at a given geometric altitude above sea level.
#[derive(Debug, Clone, Copy, Default)]
pub struct AtmoSample {
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub temperature_k: f64,
    pub speed_of_sound_m_s: f64,
    pub pressure_ratio: f64,
}

/// Sample pressure, density, temperature, and speed of sound from a declarative `AtmosphereDef`.
/// Uses piecewise log-linear interpolation on pressure/density and linear interpolation on temperature,
/// falling back cleanly to barometric exponential when `layers` is empty.
pub fn sample_atmosphere(atmo: Option<&AtmosphereDef>, altitude_m: f64) -> AtmoSample {
    let Some(atmo) = atmo else {
        return AtmoSample::default();
    };
    if altitude_m >= atmo.max_altitude_m {
        return AtmoSample::default();
    }
    let h = altitude_m.max(0.0);

    let (pressure_pa, density_kg_m3, temperature_k) = if atmo.layers.len() >= 2 {
        sample_layers(atmo, h)
    } else {
        let p = atmo.sea_level_pressure_pa * (-h / atmo.scale_height_m).exp();
        let t = 288.15;
        let rho = p * atmo.molar_mass_kg_mol / (R_UNIVERSAL * t);
        (p, rho, t)
    };

    let speed_of_sound_m_s = if temperature_k > 1.0 && atmo.molar_mass_kg_mol > 0.0 {
        (atmo.adiabatic_index * R_UNIVERSAL * temperature_k / atmo.molar_mass_kg_mol).sqrt()
    } else {
        0.0
    };
    let pressure_ratio = if atmo.sea_level_pressure_pa > 0.0 {
        (pressure_pa / atmo.sea_level_pressure_pa).clamp(0.0, 2.0)
    } else {
        0.0
    };

    AtmoSample {
        pressure_pa,
        density_kg_m3,
        temperature_k,
        speed_of_sound_m_s,
        pressure_ratio,
    }
}

fn sample_layers(atmo: &AtmosphereDef, h: f64) -> (f64, f64, f64) {
    let layers = &atmo.layers;
    if h <= layers[0].altitude_m {
        let l = &layers[0];
        return (l.pressure_pa, l.density_kg_m3, l.temperature_k);
    }
    let last = &layers[layers.len() - 1];
    if h >= last.altitude_m {
        return (0.0, 0.0, last.temperature_k);
    }

    // Binary search for bracketing layer
    let idx = layers.partition_point(|l| l.altitude_m <= h).saturating_sub(1);
    let a = &layers[idx];
    let b = &layers[idx + 1];
    let span = (b.altitude_m - a.altitude_m).max(1e-6);
    let t = ((h - a.altitude_m) / span).clamp(0.0, 1.0);

    let temp = a.temperature_k + (b.temperature_k - a.temperature_k) * t;
    let p = interp_log_or_linear(a.pressure_pa, b.pressure_pa, t);
    let rho = interp_log_or_linear(a.density_kg_m3, b.density_kg_m3, t);
    (p, rho, temp)
}

#[inline]
fn interp_log_or_linear(v0: f64, v1: f64, t: f64) -> f64 {
    if v0 > 1e-12 && v1 > 1e-12 {
        (v0.ln() * (1.0 - t) + v1.ln() * t).exp()
    } else {
        (v0 * (1.0 - t) + v1 * t).max(0.0)
    }
}
