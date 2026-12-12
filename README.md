# `orbital-ksp-sim`

Clean-room, 100% data-driven KSP-class rocket building & spaceflight simulator written in Rust.

## Flight preview

Run `./target/release/sim_app --demo --no-vsync` for the live tour. F6 starts the tour from an existing session. Esc restores it. Enter takes the controls in a practice session, then F6 returns to your own flight. Omit `--demo` for free assembly. Saves remain under `data/saves/`.

[Flight guide](docs/FLIGHT_GUIDE.md) · [Roadmap](ROADMAP.md) · [Open work](docs/BACKLOG.md) · [Measurements](docs/BENCHMARKS.md)

## Architecture

4-crate Cargo workspace with strict separation of concerns:

- **`crates/sim_audio`**: Procedural sound synthesis and audio mixing.

- **`crates/sim_data`**: Pure `serde`/`toml` schema, validator, and lock-free `Arc<GameCatalog>` loader with live hot-reload. Zero physics or graphics dependencies.
- **`crates/sim_core`**: Deterministic `f64` (`glam::DVec3` / `DQuat`) orbital & atmospheric physics kernel with zero UI/graphics dependencies:
  - 4th-order Runge-Kutta (RK4) powered/atmospheric flight integration + inverse-square gravity + $J_2$ oblateness + rotating planet frame (eastward launch velocity bonus).
  - Exact analytical two-body Keplerian rail propagation for `10×..10000×` time warp (zero energy/angular-momentum drift).
  - Real Tsiolkovsky rocket propulsion ($\dot{m} = F_{\text{vac}} / (I_{\text{sp,vac}} g_0)$, ambient-pressure thrust interpolation $F(P) = F_{\text{vac}} - (F_{\text{vac}} - F_{\text{sl}})(P/P_0)$) with stage-isolated propellant burn and dynamic CoM/inertia tensor updates.
  - Multi-stage decouplers splitting detached boosters into independently simulated `DebrisBody` entities with real equal-and-opposite separation impulse.
  - Transonic Mach drag rise $C_d(M)$, Angle-of-Attack lift & CoP-vs-CoM weathercock stability torque, and Sutton-Graves convective aeroheating + Stefan-Boltzmann radiative cooling.
  - PID-tuned SAS (`OFF`, `HOLD`, `PROGRADE`, `RETROGRADE`, `RADIAL OUT`, `NORMAL`), TVG engine gimbal + reaction wheels + aero fin authority, plus 1-click Gravity-Turn Ascent Autopilot.
  - Live osculating conic elements (`Ap`, `Pe`, `e`, `i`, `a`, `T`, `T-to-Ap/Pe`) and 192-point Keplerian ellipse sampling.
- **`crates/sim_app`**: Native Rust GPU application (`eframe` + `egui` + `glow` OpenGL 3.3+ custom 3D renderer via `egui::PaintCallback`) featuring:
  1. **Hangar / VAB**: Part catalog from `data/parts/*.toml`, Top/Bottom/Radial attach with `1×..8×` symmetry, live 3D CoM/CoP markers, stage-by-stage Δv/TWR/mass breakdown, staging editor, save/load TOML blueprints, and live TOML hot-reload.
  2. **Launchpad & 3D Flight**: Floating-origin `f64`-backed 3D rendering, planet curvature, sky-to-space atmospheric scattering transition, animated pressure-expanding engine exhaust plumes, staging debris, aeroheating glow, artificial-horizon Navball, and mission HUD.
  3. **Orbital Map View (`M`)**: Full planet + atmosphere shell + Moon (`Selene`) + analytical Keplerian orbit ellipse with projected `Ap`, `Pe`, and vessel badges.

## Declarative Data & Modding (`data/`)

Zero planet constants, propellant densities, or rocket part stats are hardcoded in Rust. Edit any file under `data/` and press **`R`** (or click **Hot-Reload TOML**) to apply live:

- `data/resources.toml` — propellants & densities (`lox`, `ch4`, `rp1`, `lh2`, `monoprop`, `ec`, `ablator`)
- `data/bodies/solar_lite.toml` — celestial bodies (`terran`, `selene`), gravity `mu_m3_s2`, `j2`, rotation period, launchpad coordinates, tabular atmosphere profile
- `data/parts/{pods,tanks,engines,structural}.toml` — all command pods, tanks, liquid engines, decouplers, fins, nosecones, heat shields, reaction wheels, parachutes
- `data/vessels/{orbital_starter,heavy_ssto_demo}.toml` — prebuilt and user-saved rocket blueprints

## Controls

| Key | Action |
|---|---|
| `Shift` / `Ctrl` | Throttle up / down |
| `Z` / `X` | Full throttle / Cut throttle |
| `Space` | Fire next stage (engines, decouplers, parachutes) |
| `W` `A` `S` `D` `Q` `E` | Pitch / Yaw / Roll |
| `T` / `1`–`5` | Toggle SAS / Hold, Prograde, Retrograde, Radial Out, Normal |
| `G` | Toggle Gravity-Turn Ascent Autopilot |
| `,` / `.` | Decrease / Increase time warp (`1×..4×` physics, `10×..10000×` on-rails) |
| `M` | Toggle Orbital Map View |
| `R` | Hot-reload all `data/**/*.toml` configs |
| `Esc` | Return to Hangar / VAB |
| Mouse Drag / Scroll | Orbit / Zoom 3D camera |

## Build, Run & Verify

```bash
# Run full automated physics & schema test suite (release)
cargo test --workspace --release

# Build optimized release binary
cargo build --workspace --release

# Headless end-to-end smoke test (TOML load + VAB + Ascent-to-Orbit + 3D mesh buffers)
./target/release/sim_app --smoke-test

# Launch interactive 3D simulator
./target/release/sim_app
```
