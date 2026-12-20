# orbital-ksp-sim

[![CI](https://github.com/bigidulka/orbital-ksp-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/bigidulka/orbital-ksp-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-2021-orange.svg)

A clean-room, 100% data-driven 3D rocket building and spaceflight simulator written in Rust (`f64` orbital & atmospheric physics, custom OpenGL 3.3 PBR/AgX renderer, Quadtree CDLOD planets, procedural DSP audio).

![Polyus IX Liftoff](docs/screenshots/01_launch.jpg)

## Visual Showcase

| Vehicle Assembly Building (4× MSAA PBR) | Terran Orbit & Hillaire Atmosphere |
| :---: | :---: |
| ![VAB Hangar](docs/screenshots/02_vab.jpg) | ![Terran Orbit](docs/screenshots/03_orbit_terran.jpg) |
| **Selene Highlands (Quadtree CDLOD)** | **Atmospheric Reentry Plasma (34 km, Mach 7+)** |
| ![Selene Highlands](docs/screenshots/04_selene.jpg) | ![Atmospheric Reentry](docs/screenshots/05_reentry.jpg) |

## Features

- **4-crate Rust workspace** with strict separation between data schemas (`sim_data`), headless physics (`sim_core`), procedural audio (`sim_audio`), and the native OpenGL renderer (`sim_app`).
- **High-precision `f64` physics kernel**:
  - 4th-order Runge-Kutta (RK4) powered and atmospheric flight with inverse-square gravity, $J_2$ oblateness, and rotating planet frame.
  - Exact analytical two-body Keplerian on-rails propagation for high time warp (`10×`–`10000×`) with zero drift.
  - Optional **Yoshida 4th-order N-body integrator** with Lagrange points (`L1`/`L2`/`L4`/`L5`).
  - Tsiolkovsky propulsion with ambient-pressure thrust interpolation, stage-isolated propellant flow, dynamic CoM/inertia updates, multi-stage decouplers, and debris persistence.
  - Transonic Mach drag, AoA lift/stability, Sutton-Graves aeroheating, ablative heat shields, multi-point terrain collisions, and **Gerstner-wave ocean buoyancy**.
  - PID-tuned SAS, gimbal/reaction-wheel/fin authority, 6DOF RCS, gravity-turn ascent autopilot, suicide-burn landing autopilot, maneuver nodes, docking/rendezvous, and persistent multi-vessel fleet.
- **Rich content catalog** (`data/`):
  - **11 celestial bodies**, **7 resources**, **75 parts**, and **13 prebuilt vessels** defined in TOML.
- **Custom OpenGL 3.3+ renderer**:
  - Floating-origin `f64`-backed rendering with **15+ PBR materials**, **AgX** tone mapping, HDR **Bloom**, **4× MSAA**, PCF shadows, and Depth SSAO.
  - **Quadtree Cube-Sphere CDLOD** planets with unified CPU/GPU terrain height.
  - Atmospheric scattering, volumetric-style engine exhaust plumes, reentry plasma glow, and **3D EVA**.
  - **GLB 2.0 loader** for custom external 3D part meshes referenced directly from TOML.
- **Procedural DSP audio (`cpal`)**: real-time synthesized rocket rumble, staging, RCS hiss, aerodynamic buffet, explosions, and vacuum low-pass muffling.
- **100% TOML modding & live hot-reload**: edit any file under `data/` and press **`R`** in-game to reload without restarting.

## Architecture

| Crate | Responsibility |
|---|---|
| `crates/sim_data` | Pure `serde`/`toml` schemas, validation, and lock-free `Arc<GameCatalog>` loader with hot-reload. |
| `crates/sim_core` | Deterministic `f64` orbital, atmospheric, thermal, buoyancy, collision, docking, and career physics kernel. |
| `crates/sim_audio` | Procedural DSP sound synthesis and mixing via `cpal`. |
| `crates/sim_app` | Native `eframe`/`egui`/`glow` 3D application (VAB hangar, flight scene, orbital map, CLI/headless modes). |

## Quickstart

### System dependencies (Linux)

```bash
sudo apt-get update
sudo apt-get install -y \
  libasound2-dev libx11-dev libxi-dev \
  libgl1-mesa-dev libxkbcommon-dev libwayland-dev
```

Windows and macOS require only a standard Rust toolchain (`rustup`).

### Build & Run

```bash
# Build optimized release binary
cargo build --release --bin sim_app

# Launch the live seamless showcase world
./target/release/sim_app --showcase

# Play the 90-second interactive tour
./target/release/sim_app --demo

# Run the headless end-to-end smoke test (TOML + VAB + Ascent-to-Orbit)
./target/release/sim_app --smoke-test

# Launch directly into free assembly / flight
./target/release/sim_app
```

On Windows, replace `./target/release/sim_app` with `.\target\release\sim_app.exe`.

### Test

```bash
cargo test --workspace
```

## Controls

| Key | Action |
|---|---|
| `Shift` / `Ctrl` | Throttle up / down |
| `Z` / `X` | Full throttle / Cut throttle |
| `Space` | Fire next stage (engines, decouplers, parachutes) |
| `W` `A` `S` `D` `Q` `E` | Pitch / Yaw / Roll |
| `T` / `1`–`5` | Toggle SAS / Hold, Prograde, Retrograde, Radial Out, Normal |
| `G` | Toggle gravity-turn ascent autopilot |
| `L` | Toggle landing gear |
| `U` + `H`/`N`/`I`/`J`/`K`/`L` | Toggle / translate 6DOF RCS |
| `Alt+1..0` | Trigger action groups |
| `,` / `.` | Decrease / increase time warp (`1×`–`4×` physics, `10×`–`10000×` on-rails) |
| `M` | Toggle orbital map view |
| `F5` / `F9` | Quicksave / Quickload |
| `F6` | Start / stop 90-second demo tour |
| `R` | Hot-reload all `data/**/*.toml` configs |
| `Esc` | Return to Hangar / VAB |
| Mouse Drag / Scroll | Orbit / Zoom 3D camera |

## Documentation

- [Flight Guide](docs/FLIGHT_GUIDE.md)
- [Roadmap](ROADMAP.md)
- [Backlog](docs/BACKLOG.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Architecture Invariants](docs/KSP_POSTMORTEM_INVARIANTS.md)

## License

Licensed under the [MIT License](LICENSE).
