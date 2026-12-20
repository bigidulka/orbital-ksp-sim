# Roadmap

Architectural invariants guiding physics and engine design are documented in [`docs/KSP_POSTMORTEM_INVARIANTS.md`](docs/KSP_POSTMORTEM_INVARIANTS.md).

## Shipped

- **Core Physics (`sim_core`)**: `f64` RK4 integration, analytical Keplerian on-rails warp, Yoshida-4 N-body option, Lagrange points (`L1`/`L2`/`L4`/`L5`), Tsiolkovsky propulsion, dynamic CoM/inertia, staging & persistent debris, transonic drag, aeroheating & ablators, multi-point terrain collisions, Gerstner-wave buoyancy, docking/rendezvous, 6DOF RCS, suicide-burn autopilot, and persistent multi-vessel fleet.
- **Data & Modding (`sim_data`)**: 11 celestial bodies, 7 resources, 75 parts, and 13 prebuilt vessels in TOML with validation, GLB 2.0 mesh loading, and live hot-reload (`R`).
- **Graphics & Audio (`sim_app`, `sim_audio`)**: 15+ PBR materials, AgX tone mapping, HDR bloom, 4× MSAA, PCF shadows, Depth SSAO, Quadtree Cube-Sphere CDLOD planets, GPU instancing, reentry plasma, 3D EVA, and procedural DSP audio (`cpal`).
- **Gameplay & UX**: VAB hangar with symmetry and staging editor, career & sandbox saves (`F5`/`F9`), maneuver nodes, orbital map (`M`), action groups (`Alt+1..0`), `--showcase` world, `--demo` 90-second tour, and headless `--smoke-test`.

## Next Milestones

- **Performance**: Improve 1% low frame times at high resolution across launch, ascent, and dense orbital scenes.
- **VAB & Catalog**: Expand part variety, fairing/truss options, and streamline multi-part selection and symmetry editing.
- **Navigation & Autopilot**: Full multi-SOI maneuver chaining, automated capture/return planning, and N-body trajectory previews.
- **Surface & Fleet**: Deeper rover suspension/slip tuning, water debris interactions, multi-launch station assembly, and expanded EVA gameplay.
- **Full Expedition Loop**: End-to-end Terran → Selene → Terran crewed landing, sample return, and recovery across save/load cycles.
