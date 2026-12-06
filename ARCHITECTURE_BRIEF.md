# `orbital-ksp-sim` — Clean-Room Data-Driven KSP-Class Spaceflight Simulator in Rust

## Goal & Architectural Philosophy
Build a **clean-room, zero-legacy, maximally modular and data-driven KSP-class rocket building & spaceflight simulator in Rust** at `/home/fsdf1234/Projects/labs/orbital-ksp-sim/`.
Everything gameplay-related (celestial bodies, atmosphere curves, rocket parts, propellants, engines, tanks, pods, decouplers, fairings, fins, RCS, SAS, presets/vessels) MUST be **declarative data in TOML** under `data/` with live hot-reload (`R` key or button) and **zero hardcoded part stats or planet constants in Rust**.

The project is split into a **clean Cargo workspace** where the physics & simulation kernel has **zero graphics dependencies**, runs deterministically in `f64` at fixed timesteps, and is verified by comprehensive unit + integration + full-ascent-to-orbit simulation tests!

---

## Workspace Structure (Strict Separation of Concerns)

```text
/home/fsdf1234/Projects/labs/orbital-ksp-sim/
├── Cargo.toml                  # Workspace root + release/dev perf profile (opt-level=3 for deps in dev!)
├── .cargo/config.toml          # lld linker (or safe default), fast incremental builds
├── README.md                   # Architecture, controls, config modding guide, physics equations
├── data/                       # 100% Data-driven game content (hot-reloadable!)
│   ├── bodies/
│   │   └── solar_lite.toml     # Home planet (Earth/Kerbin-like configurable body: R, mu, J2, rot_rate, atmosphere table, launchpad lat/lon/alt) + Moon
│   ├── resources.toml          # Propellants (Lox, Methalox/CH4, RP1, Hydrolox, MonoProp, ElectricCharge) with density kg/L & specific heat
│   ├── parts/
│   │   ├── pods.toml           # Mk1 Command Pod, Heavy Orbital Pod, Probe Core (torque, SAS, EC, drag, heat tolerance)
│   │   ├── tanks.toml          # Small/Med/Large/Heavy Methalox & RP-1 tanks (dry mass, resource capacity, dimensions, attach nodes)
│   │   ├── engines.toml        # Vacuum/Sea-level/Booster engines (SL & Vac Isp, thrust, gimbal deg, propellant ratios, throttle curve, plume color)
│   │   └── structural.toml     # Stack decouplers, nosecones/fairings, aero fins, landing legs, reaction wheels, heat shield, parachute
│   └── vessels/
│       ├── orbital_starter.toml   # Prebuilt 2-stage orbital launcher (tested to reach stable >120km orbit!)
│       └── heavy_ssto_demo.toml   # Prebuilt heavy lifter / 3-stage lunar-capable launcher
└── crates/
    ├── sim_data/               # Pure Serde/TOML schema, validation, registry, hot-reload watcher
    ├── sim_core/               # Zero-UI, f64 deterministic physics kernel (orbital, RK4/Symplectic, aero, staging, craft graph, autopilot/SAS)
    └── sim_app/                # Native Rust GPU app (eframe + egui + custom 3D wgpu/glow viewport or crisp hardware-accelerated 3D renderer)
```

---

## Deep Engineering Requirements

### 1. `crates/sim_data` — 100% Declarative Data Schema & Modding Foundation
- Clean, typed `serde` structs loaded from `data/**/*.toml` into an immutable `Arc<GameCatalog>` (so hot-reloading atomically swaps the catalog with zero lock contention):
  - `ResourceDef`: `id`, `name`, `density_kg_per_m3`, `color_rgb`
  - `BodyDef`: `id`, `name`, `radius_m: f64`, `mu_m3_s2: f64` ($GM$), `j2: f64`, `rotation_period_s: f64`, `atmosphere: Option<AtmosphereDef>` (piecewise-exponential or tabular pressure/density/temperature vs altitude, molar mass, adiabatic index $\gamma$, scale height, max altitude), `surface_color`, `atmo_color`, `parent_id`, `orbit: Option<KeplerianInit>`, `launch_site: Option<LaunchSiteDef>`
  - `PartDef`: `id`, `name`, `category` (`Pod`, `Tank`, `Engine`, `Decoupler`, `Aero`, `Utility`), `dry_mass_kg: f64`, `dimensions: PartShape` (cylinder/cone/frustum/fin with `radius_top`, `radius_bottom`, `height`), `attach_nodes: Vec<AttachNodeDef>` (`top`, `bottom`, `radial`), `drag_cd`, `cross_section_m2`, `max_temp_k`, `modules: Vec<PartModule>` (enum: `Command { reaction_torque_nm, sas_capable }`, `Tank { capacities }`, `Engine { thrust_vac_n, thrust_sl_n, isp_vac_s, isp_sl_s, gimbal_deg, mixture, min_throttle, plume }`, `Decoupler { ejection_impulse_ns }`, `AeroSurface { lift_coeff, drag_coeff, control_authority }`, `Parachute { deployed_cd, deploy_area_m2, min_pressure_pa }`, `HeatShield { ablator_kg, emissivity }`)
  - `VesselBlueprint`: tree/graph of `PartInstance` (`uid`, `part_id`, `parent_uid`, `attach_mode`, `local_offset`, `symmetry_count`, `stage_index`, `fuel_fill_ratio`) — serializable to/from TOML (`save`/`load` from Hangar!).
- Strict validation (`Catalog::validate()`) checking missing resources, invalid mass/Isp/ratios, cyclic parent links in vessels, etc., returning actionable errors.

### 2. `crates/sim_core` — Maximum-Accuracy `f64` Physics & Optimization
- **Zero-allocation hot loop**, **floating-origin / planet-centered `f64` coordinates** (`glam::DVec3`, `glam::DQuat`, `glam::DMat3`) so there is ZERO floating-point jitter from the launchpad (`0 m`) to `100,000+ km` deep space!
- **Real Rigid-Body + Composite Craft Physics (`f64`):**
  - Dynamic **Center of Mass (CoM)**, **total mass**, and **3×3 Inertia Tensor** recomputed cleanly only when fuel burns or staging occurs (`dirty` flag, zero redundant work).
  - **Tsiolkovsky Rocket Equation** emerging naturally from real mass flow rate:
    $$\dot{m} = \frac{F_{\text{vac}}}{I_{\text{sp,vac}} \cdot g_0}, \quad F(P_{\text{atm}}) = F_{\text{vac}} - (F_{\text{vac}} - F_{\text{sl}}) \cdot \frac{P_{\text{atm}}}{P_0}$$
    (exact pressure-interpolated thrust & Isp from sea level to vacuum!).
  - **Multi-stage vessel splitting (Decouplers):** firing a stage detaches child subtrees into independent simulated debris/stage bodies with real separation impulse (`ejection_impulse_ns`), while the active craft's mass, CoM, inertia, delta-V, and staging table update instantaneously!
  - **Propellant crossfeed / stage-aware fuel draw:** engines pull propellant from connected tanks in their active stage tree, automatically flame-out when dry.
- **High-Precision Orbital & Atmospheric Integrator:**
  - **RK4** (4th-order Runge-Kutta) for active atmospheric/powered flight (`fixed_dt = 1/60s` or `1/120s`, substepped during physics warp `1×..4×`), plus **exact analytical Keplerian Two-Body Rail Propagation** (`on-rails` time warp `10×`, `50×`, `250×`, `1000×`, `10000×`) when out of atmosphere with zero thrust — just like KSP!
  - **Gravity model:** inverse-square gravity $\mathbf{a}_g = -\frac{\mu}{r^3}\mathbf{r}$ + optional $J_2$ oblateness perturbation + **rotating planet frame** (surface velocity at launchpad gives real eastward launch bonus, Coriolis/centrifugal handled cleanly because integration happens in inertial frame!).
  - **Aerodynamics & Heating:**
    - Realistic multi-layer atmosphere density $\rho(h)$, pressure $P(h)$, temperature $T(h)$, speed of sound $a(h)$, Mach number $M = v_{\text{air}} / a$, dynamic pressure $q = \frac{1}{2}\rho v_{\text{air}}^2$ (**Max-Q** telemetry!).
    - Transonic drag rise curve $C_d(M)$ (subsonic → transonic wave drag peak around Mach 1.0–1.2 → supersonic decay), Angle of Attack ($\alpha$) lift & aerodynamic restoring torque (Center of Pressure vs Center of Mass — rockets with fins at bottom are aerodynamically stable; unstable rockets flip!).
    - **Sutton-Graves convective aeroheating** ($\dot{q} \propto \sqrt{\rho / R_n} v^3$) + Stefan-Boltzmann radiative cooling, heating parts on rapid ascent or reentry!
  - **Attitude Control & SAS:**
    - Engine **TVG gimbal torque** ($\mathbf{r}_{\text{engine}} \times \mathbf{F}_{\text{gimbal}}$) + **Reaction wheels** + **Aero fins**.
    - **PID-tuned SAS modes**: `OFF`, `HOLD` (stability assist), `PROGRADE`, `RETROGRADE`, `RADIAL_OUT`, `NORMAL`, plus an optional **1-click Gravity-Turn Ascent Autopilot** (for quick hands-free testing & reproducible orbit insertion!).
  - **Real-time Conic Orbital Elements & Trajectory Predictor:**
    - Computes live **Apoapsis ($h_a$)**, **Periapsis ($h_p$)**, **Eccentricity ($e$)**, **Inclination ($i$)**, **Semi-major axis ($a$)**, **Orbital Period ($T$)**, **Time to Apoapsis / Periapsis**, **True Anomaly ($\nu$)**, and samples `128–256` points along the exact Keplerian ellipse/hyperbola for rendering the orbital map line!
  - **Stage-by-stage Delta-V & TWR Calculator** (used both in Hangar VAB and Flight HUD): computes exact vacuum & sea-level $\Delta v_i = I_{\text{sp},i} g_0 \ln(m_{0,i}/m_{1,i})$ and TWR per stage.

### 3. `crates/sim_app` — Native Fast Interactive Application (Hangar + Launchpad + Flight + Orbital Map)
Pick the **cleanest, fastest-compiling, rock-solid native Rust GUI + 3D stack** that compiles reliably in this Linux/Wayland/X11 + Mesa Intel GL 4.6 environment (e.g., **`eframe` + `egui` + `glow` (OpenGL 3.3+ custom 3D renderer inside `egui::PaintCallback`)**, OR **`winit` + `wgpu` + `egui`** — **`eframe` + `glow` is strongly preferred** because it compiles ~5× faster than Bevy, has zero bloat, runs natively on Mesa Intel OpenGL 4.6 / Wayland / X11 with hardware acceleration, gives crisp 60–144 FPS with instanced/batched 3D shaders, and lets `egui` render ultra-clean mission-control HUD, VAB parts palette, staging tree, navball, and live TOML reload controls seamlessly!).

**Must implement ALL 3 core KSP game scenes smoothly in one app:**
1. **HANGAR / VAB (Sandbox Assembly):**
   - Interactive 3D orbital camera around the rocket inside a clean lit hangar grid.
   - Left panel: **Part Catalog** (loaded from `data/parts/*.toml`, categorized: Pods, Tanks, Engines, Decouplers, Aero, Utility) with live stats (`mass`, `thrust`, `Isp`, `fuel`). Click to attach to top/bottom/radial nodes (with **1× / 2× / 3× / 4× radial symmetry** toggle!), delete parts, load/save TOML blueprints, or pick preset rockets (`orbital_starter`, `heavy_ssto_demo`).
   - Right panel: **Engineering Inspector** — live stage-by-stage **Δv (SL/Vac)**, **TWR**, **Wet/Dry Mass**, **CoM / CoP markers** rendered right on the 3D rocket, and **Staging Stack editor** (reorder stages, move engines/decouplers between stages).
   - **"Hot-Reload TOML" button** — edits to any file in `data/` immediately reload stats & rebuild rocket metrics without restarting the app!
   - **"LAUNCH →"** button transitions directly to the Launchpad.
2. **LAUNCHPAD & ASCENT TO ORBIT (3D Flight View):**
   - Rocket standing physically on the Launchpad tower/pad on the curved 3D planet with sky-to-space atmospheric scattering transition (bright blue sky at 0 km → deep indigo at 30 km → pitch black stars at 70+ km!), glowing atmospheric limb, Sun directional lighting, and Earth/planet curvature!
   - **Real 3D rocket mesh** built procedurally from each part's TOML `PartShape` (nosecones, interstages, ribbed tanks, nozzles, fins, radial boosters), animated **engine exhaust plumes** that expand realistically as ambient pressure drops (under-expanded vacuum bell plume!), staging separation flying off physically, and aerodynamic heating plasma glow on high dynamic pressure / reentry.
   - **Full KSP Flight Controls & HUD:**
     - `Shift` / `Ctrl` (throttle up/down), `Z` / `X` (full / cut throttle), `Space` (fire next stage), `W/A/S/D/Q/E` (pitch/yaw/roll), `T` (SAS toggle), `1–5` (SAS modes), `,` / `.` (time warp), `M` (toggle Map View), `G` (toggle Ascent Autopilot), `R` (hot-reload configs), `Esc` / button (Revert to Launchpad / Back to Hangar).
     - **Custom-rendered 3D/2D Navball** (artificial horizon + pitch ladder + Prograde / Retrograde / Target markers + heading/pitch readout), **Altitude / Vertical Speed / Mach / Max-Q / Apoapsis / Periapsis / Fuel / Staging HUD**, and **live Perf pill** (`FPS`, `Sim step µs`, `Warp`).
3. **ORBITAL MAP VIEW (`M` key):**
   - Seamless switch to planet-scale 3D Orbital Map showing the full sphere of the planet (with day/night terminator, atmosphere shell, and surface grid/continents), Moon/child bodies, live vessel marker, **exact analytical Keplerian orbit curve** with **Ap** and **Pe** badges + altitude/ETA labels, and smooth zoom/orbit camera!

---

## Verification & Quality Bar (Non-Negotiable)
1. **Automated Physics & Gameplay Test Suite (`cargo test --workspace`):**
   - Unit tests for `sim_data` (schema loading, validation, vessel serialization round-trip, bad TOML error handling).
   - Unit tests for `sim_core`:
     - Exact Tsiolkovsky Δv verification (numerical integration of 1-stage burn in vacuum matches analytical $I_{\text{sp}} g_0 \ln(m_0/m_1)$ within `< 0.1%`).
     - Energy & angular momentum conservation over 10 full Keplerian orbits (`drift < 1e-6`).
     - Multi-stage decoupler split + mass/CoM/inertia update + debris entity creation.
     - Atmospheric pressure/density monotonicity & sea-level vs vacuum thrust interpolation.
     - **End-to-end automated Launchpad → Orbit simulation test**: loads `data/vessels/orbital_starter.toml`, launches from the pad using the built-in gravity-turn autopilot + staging, flies through Max-Q and atmosphere, stages automatically, circularizes, and **asserts a stable orbit with `periapsis > 100 km`, `apoapsis > 100 km`, `eccentricity < 0.05`!**
   - **Performance micro-benchmark test** asserting `sim_core` steps at **> 50,000 physics ticks/sec** (single-threaded `< 20 µs/tick` in release) with zero glitches.
2. **Real Build & Launch Verification:**
   - Must compile cleanly with `cargo build --workspace --release` (zero errors, minimal/zero warnings).
   - Run `nice -n 10 ionice -c 3 cargo test --workspace --release` and verify 100% pass.
   - Verify the actual GUI binary starts cleanly (e.g. headless/offscreen or `--screenshot` / `--smoke` CLI flag that renders a frame or exercises Hangar + Launchpad + Map states cleanly without panicking).

---

## Execution Rules
- Work ONLY inside `/home/fsdf1234/Projects/labs/orbital-ksp-sim/`.
- Use `nice -n 10 ionice -c 3` for heavy `cargo build`/`cargo test` commands, and keep `CARGO_BUILD_JOBS=4` so CPU stays responsive.
- Do NOT use `bevy` (too heavy/slow compile for clean-room foundation). Use **`eframe` + `egui` + `glow` + `glam` + `serde` + `toml`** (lean, ultra-fast compile, direct OpenGL 3.3+ shaders, zero legacy).
- Include a `--smoke-test` CLI flag in `sim_app` that loads `data/`, instantiates the hangar + default vessel, steps the flight simulation + builds 3D vertex buffers, prints metrics, and exits 0 (in addition to full interactive GUI launch).
- Make clean local git commits on `main` when complete (do not push).
