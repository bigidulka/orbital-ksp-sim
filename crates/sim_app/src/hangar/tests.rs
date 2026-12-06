use super::*;
use glam::Vec3;
use sim_core::craft::compute_vessel_local_positions;
use sim_core::{analyze_staging, Vessel};
use sim_data::{AttachMode, GameCatalog, PartInstance};
use std::path::PathBuf;

fn test_catalog() -> std::sync::Arc<GameCatalog> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data");
    GameCatalog::load_from_dir(dir).expect("workspace data catalog should load cleanly")
}

#[test]
fn undo_redo_tracks_mutations_and_caps_history() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    assert!(!hangar.can_undo());
    assert!(!hangar.can_redo());

    let init_parts = hangar.blueprint.parts.len();
    hangar.selected_uid = Some(1);
    hangar.attach_mode = AttachMode::Radial;
    hangar.symmetry_count = 4;
    hangar.attach_part("fin_delta", &catalog);

    assert_eq!(hangar.blueprint.parts.len(), init_parts + 1);
    assert!(hangar.can_undo());
    assert!(!hangar.can_redo());

    hangar.undo();
    assert_eq!(hangar.blueprint.parts.len(), init_parts);
    assert!(!hangar.can_undo());
    assert!(hangar.can_redo());

    hangar.redo();
    assert_eq!(hangar.blueprint.parts.len(), init_parts + 1);
    assert!(hangar.can_undo());
    assert!(!hangar.can_redo());

    // Verify history cap at MAX_UNDO_HISTORY
    for i in 0..(MAX_UNDO_HISTORY + 10) {
        hangar.set_selected_fuel_ratio(((i % 10) as f64) * 0.1);
    }
    assert!(hangar.undo_stack.len() <= MAX_UNDO_HISTORY);
}

#[test]
fn duplicate_and_new_blank_produce_valid_vessels() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.new_blank(&catalog);
    assert_eq!(hangar.blueprint.parts.len(), 1);
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    hangar.attach_mode = AttachMode::Bottom;
    hangar.attach_part("tank_methalox_med", &catalog);
    let tank_uid = hangar.selected_uid.unwrap();
    hangar.duplicate_selected(&catalog);
    assert_eq!(hangar.blueprint.parts.len(), 3);
    assert_ne!(hangar.selected_uid, Some(tank_uid));
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn swap_part_type_preserves_subtree_and_resnaps_children() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Select upper-stage tank (#4: tank_methalox_med, h=3.40) and swap to tank_methalox_small (h=1.85)
    let orig_count = hangar.blueprint.parts.len();
    hangar.selected_uid = Some(4);
    hangar.swap_part_type("tank_methalox_small", &catalog);

    assert_eq!(hangar.blueprint.parts.len(), orig_count);
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    let swapped_tank = hangar.blueprint.parts.iter().find(|p| p.uid == 4).unwrap();
    assert_eq!(swapped_tank.part_id, "tank_methalox_small");

    // Child engine #5 (eng_raptor_vac, h=1.20) should be snapped flush at -(1.85/2 + 1.20/2) = -1.525
    let child_eng = hangar.blueprint.parts.iter().find(|p| p.uid == 5).unwrap();
    assert!(
        (child_eng.local_offset[1] - (-1.525)).abs() < 1e-4,
        "Expected child engine flush at -1.525, got {}",
        child_eng.local_offset[1]
    );
}

#[test]
fn auto_stage_orders_multistage_and_radial_boosters() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Scramble all stages to 0, then auto-stage
    for p in &mut hangar.blueprint.parts {
        p.stage_index = 0;
    }
    hangar.auto_stage(&catalog);

    let stage_of = |uid: u64| {
        hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == uid)
            .unwrap()
            .stage_index
    };

    assert_eq!(stage_of(1), 0, "pod should be stage 0");
    assert_eq!(stage_of(2), 0, "parachute should be stage 0");
    assert_eq!(stage_of(4), 1, "upper tank should be stage 1");
    assert_eq!(stage_of(5), 1, "upper engine should be stage 1");
    assert_eq!(stage_of(6), 1, "interstage decoupler should fire in stage 1");
    assert_eq!(stage_of(7), 2, "lower booster tank should be stage 2");
    assert_eq!(stage_of(8), 2, "lower booster engine should be stage 2");

    // Now attach radial decoupler + radial SRB onto lower tank #7 and auto-stage again
    hangar.selected_uid = Some(7);
    hangar.attach_mode = AttachMode::Radial;
    hangar.symmetry_count = 2;
    hangar.attach_part("decoupler_radial", &catalog);
    let rdec_uid = hangar.blueprint.parts.last().unwrap().uid;
    hangar.selected_uid = Some(rdec_uid);
    hangar.attach_mode = AttachMode::Radial;
    hangar.attach_part("srb_hammer_radial", &catalog);
    let srb_uid = hangar.blueprint.parts.last().unwrap().uid;

    hangar.auto_stage(&catalog);
    let srb_stage = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == srb_uid)
        .unwrap()
        .stage_index;
    let rdec_stage = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == rdec_uid)
        .unwrap()
        .stage_index;
    assert!(
        srb_stage > rdec_stage,
        "Radial SRB (S{srb_stage}) must ignite before its radial decoupler (S{rdec_stage})"
    );
}

#[test]
fn tweakables_modify_fuel_symmetry_offset_and_stage() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Fuel fill tweak on tank #7
    hangar.selected_uid = Some(7);
    hangar.set_selected_fuel_ratio(0.65);
    assert!(
        (hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 7)
            .unwrap()
            .fuel_fill_ratio
            - 0.65)
            .abs()
            < 1e-6
    );

    // Symmetry & vertical slide tweak on radial fin #9
    hangar.selected_uid = Some(9);
    let orig_y = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 9)
        .unwrap()
        .local_offset[1];
    hangar.set_selected_symmetry(6);
    assert_eq!(
        hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 9)
            .unwrap()
            .symmetry_count,
        6
    );
    hangar.set_selected_vertical_offset(0.5);
    let new_y = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 9)
        .unwrap()
        .local_offset[1];
    assert!((new_y - (orig_y + 0.5)).abs() < 1e-6);

    // Direct stage set
    hangar.set_selected_stage(3);
    assert_eq!(
        hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 9)
            .unwrap()
            .stage_index,
        3
    );
}

#[test]
fn engineering_checks_detect_good_and_bad_designs() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("starship_heavy_2stage", &catalog);
    let checks = hangar.run_engineering_checks(&catalog);
    assert!(
        !checks.iter().any(|c| c.severity == CheckSeverity::Error),
        "starship_heavy_2stage should pass with zero errors: {checks:#?}"
    );
    assert!(
        checks.iter().any(|c| c.code == "DV_ORBIT_READY"),
        "starship_heavy_2stage should exceed 4500 m/s vac dV: {checks:#?}"
    );

    // Build broken vessel: pod + methalox engine with RP-1 tank -> MISSING_PROPELLANT error
    hangar.new_blank(&catalog);
    hangar.attach_mode = AttachMode::Bottom;
    hangar.attach_part("tank_rp1_large", &catalog);
    hangar.attach_part("eng_raptor_vac", &catalog);
    let bad_checks = hangar.run_engineering_checks(&catalog);
    assert!(
        bad_checks.iter().any(|c| c.code == "MISSING_PROPELLANT"),
        "Expected MISSING_PROPELLANT check, got: {bad_checks:#?}"
    );
}

#[test]
fn ray_picking_hits_expected_parts_and_misses_empty_space() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Pod #1 sits at origin (0, 0, 0): horizontal ray along -X from (10, 0, 0) must hit #1
    let hit_pod = hangar.pick_part_from_ray(&catalog, Vec3::new(10.0, 0.0, 0.0), Vec3::NEG_X);
    assert_eq!(hit_pod, Some(1), "Ray through origin should pick root pod #1");

    // Lower RP-1 tank #7 center is around y ~ -9.0m; cast directly through its computed center
    let positions = compute_vessel_local_positions(&hangar.blueprint);
    let tank7_pos = positions[&7].as_vec3();
    let hit_tank = hangar.pick_part_from_ray(
        &catalog,
        Vec3::new(10.0, tank7_pos.y + 1.0, 0.0),
        Vec3::NEG_X,
    );
    assert_eq!(hit_tank, Some(7), "Ray through lower tank should pick #7");

    // Radial fin #9 (4x symmetry) sits on tank #7 at offset [0.90, -2.35, 0.0]
    // At k=1 (90 deg), fin extends along +Z, so a ray along -X at z = +1.35 hits the fin!
    let fin9_y = positions[&9].y as f32;
    let hit_fin = hangar.pick_part_from_ray(
        &catalog,
        Vec3::new(10.0, fin9_y - 0.2, 1.35),
        Vec3::NEG_X,
    );
    assert_eq!(hit_fin, Some(9), "Ray through 90-deg symmetric fin should pick #9");

    // Ray way off in empty space should miss
    let miss = hangar.pick_part_from_ray(&catalog, Vec3::new(10.0, 50.0, 0.0), Vec3::NEG_X);
    assert_eq!(miss, None);

    // Tree order should visit every part exactly once with root at depth 0
    let tree = hangar.part_tree_order();
    assert_eq!(tree.len(), hangar.blueprint.parts.len());
    assert_eq!(tree[0], (1, 0));
}

#[test]
fn all_new_vessel_presets_have_sound_engineering_and_filter_search_works() {
    let catalog = test_catalog();
    let body = catalog.home_body().unwrap();
    let g = body.surface_gravity_m_s2();

    // Verify starship_heavy_2stage, sounding_hop, and moon_lander_demo exist and pass checks
    for (key, min_dv, min_twr) in [
        ("orbital_starter", 3600.0, 1.35),
        ("heavy_ssto_demo", 5000.0, 1.30),
        ("starship_heavy_2stage", 4800.0, 1.50),
        ("sounding_hop", 1500.0, 2.00),
        ("moon_lander_demo", 4500.0, 1.50),
    ] {
        let bp = catalog
            .vessels
            .get(key)
            .unwrap_or_else(|| panic!("missing vessel preset '{key}'"));
        let dv = analyze_staging(bp, &catalog, g);
        let first_twr = dv.stages.first().map(|s| s.twr_sl).unwrap_or(0.0);
        assert!(
            dv.total_dv_vac_m_s >= min_dv,
            "Preset '{key}' vac dV {:.1} < expected {min_dv}",
            dv.total_dv_vac_m_s
        );
        assert!(
            first_twr >= min_twr,
            "Preset '{key}' SL TWR {:.2} < expected {min_twr}",
            first_twr
        );

        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset(key, &catalog);
        let checks = hangar.run_engineering_checks(&catalog);
        assert!(
            !checks.iter().any(|c| c.severity == CheckSeverity::Error),
            "Preset '{key}' should have zero engineering errors: {checks:#?}"
        );
        assert!(
            !checks.iter().any(|c| c.code == "AERO_UNSTABLE"),
            "Preset '{key}' should be aerodynamically stable (CoP <= CoM): {checks:#?}"
        );
    }

    // Verify search_query filtering across categories
    let mut hangar = HangarState::new(&catalog);
    hangar.search_query = "raptor".into();
    let matches = hangar.filtered_catalog_parts(&catalog);
    assert!(
        matches.len() >= 2,
        "Expected >= 2 Raptor-family parts, got {}",
        matches.len()
    );
}

#[test]
fn open_stack_nodes_lists_only_unoccupied_endpoints() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.new_blank(&catalog);

    // Blank pod_mk1 has both Top (+0.575) and Bottom (-0.575) nodes open
    let nodes = hangar.open_stack_nodes(&catalog);
    assert_eq!(nodes.len(), 2, "Single pod should expose 2 open stack nodes");
    assert!(nodes
        .iter()
        .any(|&(u, m, p)| u == 1 && m == AttachMode::Top && (p.y - 0.575).abs() < 1e-3));
    assert!(nodes
        .iter()
        .any(|&(u, m, p)| u == 1 && m == AttachMode::Bottom && (p.y + 0.575).abs() < 1e-3));

    // Attach a tank below the pod -> pod's Bottom node is now occupied, tank's Top is occupied,
    // so open nodes are pod's Top and tank's Bottom!
    hangar.attach_mode = AttachMode::Bottom;
    hangar.attach_part("tank_methalox_med", &catalog);
    let tank_uid = hangar.selected_uid.unwrap();
    let nodes_after = hangar.open_stack_nodes(&catalog);
    assert_eq!(
        nodes_after.len(),
        2,
        "Pod + Tank stack should still have 2 open ends"
    );
    assert!(nodes_after
        .iter()
        .any(|&(u, m, _)| u == 1 && m == AttachMode::Top));
    assert!(nodes_after
        .iter()
        .any(|&(u, m, _)| u == tank_uid && m == AttachMode::Bottom));
    assert!(!nodes_after
        .iter()
        .any(|&(u, m, _)| u == 1 && m == AttachMode::Bottom));
    assert!(!nodes_after
        .iter()
        .any(|&(u, m, _)| u == tank_uid && m == AttachMode::Top));
}

#[test]
fn magnetic_stack_node_snap_and_attach_at_snap_work_end_to_end() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.new_blank(&catalog);

    // Ray passes 0.40 m off-axis near pod #1's bottom node (0, -0.575, 0) -> within 0.95 m capture radius!
    let snap = hangar
        .compute_snap_target_from_ray(
            &catalog,
            "tank_methalox_med",
            4,
            true,
            Vec3::new(10.0, -0.75, 0.40),
            Vec3::NEG_X,
        )
        .expect("Expected magnetic snap to pod #1 bottom node");

    assert!(snap.is_stack_node);
    assert_eq!(snap.parent_uid, 1);
    assert_eq!(snap.attach_mode, AttachMode::Bottom);
    assert_eq!(
        snap.symmetry_count, 1,
        "Stack nodes always snap with 1x symmetry"
    );
    // Expected offset: pod bottom (-0.575) - tank top (1.70) = -2.275
    assert!(
        (snap.local_offset[1] - (-2.275)).abs() < 1e-4,
        "Expected exact stack offset -2.275, got {}",
        snap.local_offset[1]
    );

    let before_count = hangar.blueprint.parts.len();
    hangar.attach_at_snap("tank_methalox_med", &snap, &catalog);
    assert_eq!(hangar.blueprint.parts.len(), before_count + 1);
    assert!(hangar.can_undo());
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn radial_wall_snap_quantizes_height_and_preserves_symmetry() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.new_blank(&catalog);
    hangar.attach_mode = AttachMode::Bottom;
    hangar.attach_part("tank_rp1_large", &catalog);
    let tank_uid = hangar.selected_uid.unwrap();
    let positions = compute_vessel_local_positions(&hangar.blueprint);
    let tank_y = positions[&tank_uid].y as f32;

    // Cast a ray at tank #2's mid-lower wall with a radial-only fin (cannot stack-snap)
    // Target local_y ~ -1.13 -> angle_snap=true quantizes to -1.25 (nearest 0.25m step)!
    let snap_fin = hangar
        .compute_snap_target_from_ray(
            &catalog,
            "fin_delta",
            4,
            true,
            Vec3::new(10.0, tank_y - 1.13, 0.0),
            Vec3::NEG_X,
        )
        .expect("Expected radial wall snap for fin_delta on tank wall");

    assert!(!snap_fin.is_stack_node);
    assert_eq!(snap_fin.parent_uid, tank_uid);
    assert_eq!(snap_fin.attach_mode, AttachMode::Radial);
    assert_eq!(snap_fin.symmetry_count, 4);
    assert!(
        (snap_fin.local_offset[0] - 0.90).abs() < 1e-3,
        "Fin root should sit flush on tank radius 0.90m, got {}",
        snap_fin.local_offset[0]
    );
    assert!(
        (snap_fin.local_offset[1] - (-1.25)).abs() < 1e-4,
        "Angle-snap should quantize -1.13 to -1.25, got {}",
        snap_fin.local_offset[1]
    );

    // With angle_snap=false, Y offset should track the exact ray hit (~ -1.13)
    let snap_free = hangar
        .compute_snap_target_from_ray(
            &catalog,
            "fin_delta",
            4,
            false,
            Vec3::new(10.0, tank_y - 1.13, 0.0),
            Vec3::NEG_X,
        )
        .expect("Expected free radial wall snap");
    assert!(
        (snap_free.local_offset[1] - (-1.13)).abs() < 0.02,
        "Free snap should preserve exact Y ~ -1.13, got {}",
        snap_free.local_offset[1]
    );

    // Commit radial fin via attach_at_snap and validate blueprint
    hangar.attach_at_snap("fin_delta", &snap_fin, &catalog);
    let placed = hangar.blueprint.parts.last().unwrap();
    assert_eq!(placed.symmetry_count, 4);
    assert_eq!(placed.attach_mode, AttachMode::Radial);
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn grab_and_reparent_subtree_preserves_children_and_undo() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Root pod cannot be detached
    assert!(hangar.grab_subtree(1, &catalog).is_none());

    let pre_grab_parts = hangar.blueprint.parts.clone();
    let pre_grab_undo_len = hangar.undo_stack.len();

    // Grab lower booster stage rooted at tank #7 (carries lower engine #8 and radial fins #9)
    let subtree = hangar
        .grab_subtree(7, &catalog)
        .expect("Expected to detach lower booster subtree rooted at #7");
    assert_eq!(subtree.root_uid, 7);
    assert_eq!(subtree.root_part_id, "tank_rp1_large");
    assert_eq!(
        subtree.parts.len(),
        3,
        "Subtree should include tank #7, engine #8, fins #9"
    );
    assert_eq!(subtree.parts[0].uid, 7);
    assert_eq!(subtree.parts[0].parent_uid, None);
    assert!(subtree
        .parts
        .iter()
        .any(|p| p.uid == 8 && p.parent_uid == Some(7)));
    assert!(subtree
        .parts
        .iter()
        .any(|p| p.uid == 9 && p.parent_uid == Some(7)));
    assert_eq!(
        hangar.undo_stack.len(),
        pre_grab_undo_len,
        "Grabbing alone must not push undo until committed"
    );

    // Vacated bottom node on interstage decoupler #6 should immediately light up as open!
    let open_nodes = hangar.open_stack_nodes(&catalog);
    assert!(
        open_nodes
            .iter()
            .any(|&(u, mode, _)| u == 6 && mode == AttachMode::Bottom),
        "Decoupler #6 bottom node must become snap-eligible after grabbing #7"
    );

    // Insert an extra decoupler onto #6's vacated bottom node, then re-attach the detached
    // lower stage subtree below the new decoupler via magnetic ray snapping!
    hangar.selected_uid = Some(6);
    hangar.attach_mode = AttachMode::Bottom;
    hangar.attach_part("decoupler_125", &catalog);
    let new_dec_uid = hangar.selected_uid.unwrap();

    let new_dec_bottom = hangar
        .open_stack_nodes(&catalog)
        .into_iter()
        .find(|&(u, m, _)| u == new_dec_uid && m == AttachMode::Bottom)
        .map(|(_, _, pos)| pos)
        .expect("New decoupler should expose an open Bottom stack node");

    let snap = hangar
        .compute_snap_target_from_ray(
            &catalog,
            &subtree.root_part_id,
            4,
            true,
            Vec3::new(10.0, new_dec_bottom.y, 0.15),
            Vec3::NEG_X,
        )
        .expect("Subtree root should snap magnetically onto new decoupler bottom node");
    assert!(snap.is_stack_node);
    assert_eq!(snap.parent_uid, new_dec_uid);
    assert_eq!(snap.attach_mode, AttachMode::Bottom);

    assert!(hangar.place_subtree_at_snap(&subtree, &snap, &catalog));
    assert!(hangar.dirty);
    let placed_root_uid = hangar
        .selected_uid
        .expect("Placed subtree root should be selected");

    // Verify all children stayed intact under the placed root and full vessel compiles cleanly
    let reattached_tank = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == placed_root_uid)
        .unwrap();
    assert_eq!(reattached_tank.part_id, "tank_rp1_large");
    assert_eq!(reattached_tank.parent_uid, Some(new_dec_uid));
    assert_eq!(reattached_tank.attach_mode, AttachMode::Bottom);
    assert_eq!(reattached_tank.symmetry_count, 1);
    let attached_children: Vec<&PartInstance> = hangar
        .blueprint
        .parts
        .iter()
        .filter(|p| p.parent_uid == Some(placed_root_uid))
        .collect();
    assert_eq!(
        attached_children.len(),
        2,
        "Tank should retain engine and radial fins"
    );
    assert!(attached_children
        .iter()
        .any(|p| p.part_id == "eng_kestrel_sl"));
    assert!(attached_children.iter().any(|p| p.part_id == "fin_delta"));
    catalog.validate_vessel(&hangar.blueprint).unwrap();
    Vessel::from_blueprint(&hangar.blueprint, &catalog)
        .expect("Reparented vessel must instantiate cleanly");

    // Single Ctrl+Z restores the exact pre-grab rocket!
    hangar.undo();
    assert_eq!(hangar.blueprint.parts.len(), pre_grab_parts.len());
    for (actual, expected) in hangar.blueprint.parts.iter().zip(pre_grab_parts.iter()) {
        assert_eq!(actual.uid, expected.uid);
        assert_eq!(actual.part_id, expected.part_id);
        assert_eq!(actual.parent_uid, expected.parent_uid);
        assert_eq!(actual.attach_mode, expected.attach_mode);
        assert_eq!(actual.local_offset, expected.local_offset);
    }

    // Also verify direct reparenting without intermediate part insertion preserves exact UIDs!
    let subtree2 = hangar
        .grab_subtree(7, &catalog)
        .expect("Expected to detach #7 again");
    let dec6_bottom = hangar
        .open_stack_nodes(&catalog)
        .into_iter()
        .find(|&(u, m, _)| u == 6 && m == AttachMode::Bottom)
        .map(|(_, _, pos)| pos)
        .expect("Decoupler #6 bottom node should be open");
    let snap2 = hangar
        .compute_snap_target_from_ray(
            &catalog,
            &subtree2.root_part_id,
            1,
            true,
            Vec3::new(10.0, dec6_bottom.y, 0.0),
            Vec3::NEG_X,
        )
        .expect("Subtree should snap directly back onto #6");
    assert!(hangar.place_subtree_at_snap(&subtree2, &snap2, &catalog));
    assert_eq!(hangar.selected_uid, Some(7));
    assert!(hangar
        .blueprint
        .parts
        .iter()
        .any(|p| p.uid == 8 && p.parent_uid == Some(7)));
    assert!(hangar
        .blueprint
        .parts
        .iter()
        .any(|p| p.uid == 9 && p.parent_uid == Some(7)));
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn cancel_and_discard_subtree_behave_like_ksp1() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    let orig_count = hangar.blueprint.parts.len();
    let undo_before = hangar.undo_stack.len();

    // Grab lower stage #7 and cancel -> restores exact blueprint without polluting undo stack
    let grabbed = hangar
        .grab_subtree(7, &catalog)
        .expect("Expected to detach lower stage #7");
    assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
    hangar.cancel_subtree_grab(grabbed);
    assert_eq!(hangar.blueprint.parts.len(), orig_count);
    assert_eq!(hangar.selected_uid, Some(7));
    assert_eq!(
        hangar.undo_stack.len(),
        undo_before,
        "Canceling a subtree grab must not pollute the undo stack"
    );

    // Grab again and discard onto parts palette -> removes subtree & pushes one undo step
    let grabbed_again = hangar
        .grab_subtree(7, &catalog)
        .expect("Expected to detach lower stage #7 again");
    hangar.discard_subtree(grabbed_again);
    assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
    assert_eq!(hangar.undo_stack.len(), undo_before + 1);
    assert!(!hangar
        .blueprint
        .parts
        .iter()
        .any(|p| p.uid == 7 || p.uid == 8 || p.uid == 9));

    // Undo restores the discarded subtree cleanly
    hangar.undo();
    assert_eq!(hangar.blueprint.parts.len(), orig_count);
    assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 7));
    assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 8));
    assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 9));
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn nudge_and_reset_part_offset_clamp_and_update_com() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Root pod cannot be nudged or reset
    assert!(!hangar.nudge_part_offset(1, [0.5, 0.0, 0.0], &catalog));
    assert!(!hangar.reset_part_offset(1, &catalog));

    // Non-finite or zero deltas are rejected
    assert!(!hangar.nudge_part_offset(7, [f64::NAN, 0.0, 0.0], &catalog));
    assert!(!hangar.nudge_part_offset(7, [0.0, 0.0, 0.0], &catalog));

    let vessel_before = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
    let com_before = vessel_before.mass_props.com_body;
    let orig_offset = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 7)
        .unwrap()
        .local_offset;
    let undo_before = hangar.undo_stack.len();

    // Consecutive nudges on the same part coalesce into a single undo entry and shift CoM
    assert!(hangar.nudge_part_offset(7, [0.25, -0.5, 0.0], &catalog));
    assert!(hangar.nudge_part_offset(7, [0.25, -0.5, 0.0], &catalog));
    assert_eq!(
        hangar.undo_stack.len(),
        undo_before + 1,
        "Consecutive nudges on the same part should coalesce into one undo step"
    );
    let shifted = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 7)
        .unwrap()
        .local_offset;
    assert!((shifted[0] - (orig_offset[0] + 0.5)).abs() < 1e-6);
    assert!((shifted[1] - (orig_offset[1] - 1.0)).abs() < 1e-6);

    let vessel_after = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
    assert!(
        (vessel_after.mass_props.com_body - com_before).length() > 0.05,
        "Nudging heavy lower tank should visibly shift vessel CoM"
    );

    // Extreme nudge clamps cleanly within [-3.5..3.5] m of nominal attach offset
    assert!(hangar.nudge_part_offset(7, [50.0, -50.0, 50.0], &catalog));
    let clamped = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 7)
        .unwrap()
        .local_offset;
    assert!(clamped.iter().all(|v| v.is_finite()));
    assert!((clamped[0] - (orig_offset[0] + MAX_OFFSET_NUDGE_M)).abs() < 1e-6);
    assert!((clamped[1] - (orig_offset[1] - MAX_OFFSET_NUDGE_M)).abs() < 1e-6);
    assert!((clamped[2] - (orig_offset[2] + MAX_OFFSET_NUDGE_M)).abs() < 1e-6);

    // Reset restores exact canonical stack alignment
    assert!(hangar.reset_part_offset(7, &catalog));
    let reset = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == 7)
        .unwrap()
        .local_offset;
    assert!(
        (reset[0] - orig_offset[0]).abs() < 1e-4
            && (reset[1] - orig_offset[1]).abs() < 1e-4
            && (reset[2] - orig_offset[2]).abs() < 1e-4,
        "Expected reset offset {:?}, got {:?}",
        orig_offset,
        reset
    );
    // Second reset when already canonical is a no-op returning false
    assert!(!hangar.reset_part_offset(7, &catalog));
}
