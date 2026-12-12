use super::*;
use glam::Vec3;
use sim_core::craft::compute_vessel_local_positions;
use sim_core::Vessel;
use sim_data::{AttachMode, GameCatalog};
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
fn park_and_unpark_subtree_with_ray_pick_and_undo() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    let orig_count = hangar.blueprint.parts.len();
    let undo_before = hangar.undo_stack.len();

    // Grab lower stage subtree (#7 lower tank + #8 engine + #9 radial fins)
    let grabbed = hangar
        .grab_subtree(7, &catalog)
        .expect("Lower stage #7 should detach as a 3-part subtree");
    assert_eq!(grabbed.parts.len(), 3);
    assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
    // Root pod cannot be grabbed into mid-air
    assert!(hangar.grab_subtree(1, &catalog).is_none());

    // Park the held subtree hovering in mid-air at (5.0, 2.0, 0.0)
    let park_pos = Vec3::new(5.0, 2.0, 0.0);
    let parked_id = hangar.park_subtree(grabbed, park_pos);
    assert_eq!(hangar.parked_subtrees.len(), 1);
    assert_eq!(hangar.parked_subtrees[0].id, parked_id);
    assert_eq!(
        hangar.undo_stack.len(),
        undo_before + 1,
        "Parking a detached subtree should push 1 atomic undo step for the detach"
    );

    // Ray aimed at the parked ghost tank body hits parked_id; ray into empty space misses
    let hit = hangar.pick_parked_subtree_from_ray(
        &catalog,
        Vec3::new(5.0, 2.0, 12.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    assert_eq!(hit, Some(parked_id));

    // Ray aimed at the parked ghost's child engine hanging below the tank also hits parked_id!
    let poses = compute_subtree_part_poses(&hangar.parked_subtrees[0].subtree, park_pos);
    let engine_pos = poses[1].1;
    let hit_child = hangar.pick_parked_subtree_from_ray(
        &catalog,
        engine_pos + Vec3::new(0.0, 0.0, 10.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    assert_eq!(hit_child, Some(parked_id));

    let miss = hangar.pick_parked_subtree_from_ray(
        &catalog,
        Vec3::new(-8.0, 20.0, 12.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    assert_eq!(miss, None);

    // Park a fresh catalog part in mid-air as well, then delete it cleanly
    let fresh_id = hangar
        .park_new_part(
            "tank_methalox_small",
            1,
            Vec3::new(-4.0, 3.0, 0.0),
            &catalog,
        )
        .expect("park_new_part should create a floating ghost");
    assert_eq!(hangar.parked_subtrees.len(), 2);
    assert!(hangar.delete_parked_subtree(fresh_id));
    assert!(!hangar.delete_parked_subtree(fresh_id));
    assert_eq!(hangar.parked_subtrees.len(), 1);

    // Unpark the lower stage back into the cursor hand, snap it back onto decoupler #6
    let unparked = hangar
        .unpark_subtree(parked_id)
        .expect("unpark_subtree should return parked subtree");
    assert!(hangar.parked_subtrees.is_empty());
    assert_eq!(unparked.parts.len(), 3);
    assert_eq!(unparked.original_blueprint.parts.len(), orig_count - 3);

    let dec_bottom = hangar
        .open_stack_nodes(&catalog)
        .into_iter()
        .find(|&(u, m, _)| u == 6 && m == AttachMode::Bottom)
        .map(|(_, _, pos)| pos)
        .expect("Decoupler #6 bottom node should be open");
    let snap = hangar
        .compute_snap_target_from_ray(
            &catalog,
            &unparked.root_part_id,
            1,
            true,
            Vec3::new(10.0, dec_bottom.y, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
        )
        .expect("Should magnetically snap unparked subtree onto decoupler #6");
    assert!(hangar.place_subtree_at_snap(&unparked, &snap, &catalog));
    assert_eq!(hangar.blueprint.parts.len(), orig_count);
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    // Undo history now faithfully records every parked ghost operation (park_new_part + delete_parked_subtree
    // + re-attach + original detach), so undoing back through the stack cleanly restores the full rocket
    // with ZERO duplicated parked ghosts!
    hangar.undo(); // revert re-attach
    assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
    hangar.undo(); // revert delete_parked_subtree
    hangar.undo(); // revert park_new_part
    hangar.undo(); // revert original detach + park_subtree
    assert_eq!(hangar.blueprint.parts.len(), orig_count);
    assert!(hangar.parked_subtrees.is_empty());
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    // Loading a preset or blank rocket clears parked ghost subtrees
    let _ = hangar.park_new_part("pod_mk1", 1, Vec3::new(2.0, 1.0, 0.0), &catalog);
    assert_eq!(hangar.parked_subtrees.len(), 1);
    hangar.new_blank(&catalog);
    assert!(hangar.parked_subtrees.is_empty());
}

#[test]
fn shift_root_vertical_moves_entire_vessel_and_coalesces_undo() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    let pos_before = compute_vessel_local_positions(&hangar.blueprint);
    let vessel_before = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
    let clearance_before =
        vessel_before.mass_props.com_body.y - vessel_before.mass_props.bottom_extent_m;
    let undo_before = hangar.undo_stack.len();

    // Multiple smooth vertical drag increments coalesce into a single undo entry
    hangar.shift_root_offset([3.0, 2.5, -4.0], &catalog);
    hangar.move_root_vertical(1.5, &catalog);
    assert_eq!(
        hangar.undo_stack.len(),
        undo_before + 1,
        "Consecutive root vertical lifts should coalesce into 1 undo step"
    );

    // X/Z stay locked to 0.0 (centered on thrust axis), Y shifted by +4.0 m
    let root_off = hangar.root_world_offset();
    assert!(root_off.x.abs() < 1e-6 && root_off.z.abs() < 1e-6);
    assert!((root_off.y - 4.0).abs() < 1e-5);

    // Every single part in the vessel moved up by +4.0 m identically
    let pos_after = compute_vessel_local_positions(&hangar.blueprint);
    for (uid, before) in &pos_before {
        let after = pos_after[uid];
        assert!((after.x - before.x).abs() < 1e-6);
        assert!((after.z - before.z).abs() < 1e-6);
        assert!(
            (after.y - (before.y + 4.0)).abs() < 1e-6,
            "Part #{uid} should shift +4.0 m vertically"
        );
    }

    // Launchpad CoM-above-bottom clearance stays invariant (never breaks launchpad placement!)
    let vessel_after = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
    let clearance_after =
        vessel_after.mass_props.com_body.y - vessel_after.mass_props.bottom_extent_m;
    assert!(
        (clearance_after - clearance_before).abs() < 1e-6,
        "Launchpad clearance must be invariant under VAB vertical lift"
    );

    // Extreme lift clamps cleanly to [ROOT_Y_MIN_M, ROOT_Y_MAX_M]
    hangar.shift_root_offset([0.0, 500.0, 0.0], &catalog);
    assert!((hangar.root_world_offset().y - ROOT_Y_MAX_M as f32).abs() < 1e-5);
    hangar.shift_root_offset([0.0, -500.0, 0.0], &catalog);
    assert!((hangar.root_world_offset().y - ROOT_Y_MIN_M as f32).abs() < 1e-5);

    // Single undo reverts the entire root lift drag back to Y = 0
    hangar.undo();
    assert!(hangar.root_world_offset().y.abs() < 1e-5);
}

#[test]
fn compute_subtree_part_poses_preserves_multi_part_chain() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    let orig_positions = compute_vessel_local_positions(&hangar.blueprint);
    let root_orig = orig_positions[&7].as_vec3();

    // Grab lower stage subtree (#7 tank, #8 engine, #9 4x fins)
    let subtree = hangar
        .grab_subtree(7, &catalog)
        .expect("Lower stage #7 should grab cleanly");
    assert_eq!(subtree.parts.len(), 3);

    let hover_root = Vec3::new(4.5, 6.25, -2.0);
    let poses = compute_subtree_part_poses(&subtree, hover_root);
    assert_eq!(poses.len(), 3);

    // Verify each part's relative offset from the subtree root & symmetry count match exactly
    for (idx, inst) in subtree.parts.iter().enumerate() {
        let (ref part_id, world_pos, sym) = poses[idx];
        assert_eq!(part_id, &inst.part_id);
        assert_eq!(sym, inst.symmetry_count);
        let expected_rel = orig_positions[&inst.uid].as_vec3() - root_orig;
        let actual_rel = world_pos - hover_root;
        assert!(
            (actual_rel - expected_rel).length() < 1e-4,
            "Subtree part #{} ({}) relative offset mismatch: expected {:?}, got {:?}",
            inst.uid,
            part_id,
            expected_rel,
            actual_rel
        );
    }

    // Verify free-air cursor plane projection tracks cursor in VAB bounds
    let anchor = Vec3::new(0.0, 3.0, 0.0);
    let cam_eye = Vec3::new(0.0, 3.0, 15.0);
    let projected = project_ray_to_vab_plane(
        cam_eye,
        (Vec3::new(3.5, 5.0, 0.0) - cam_eye).normalize(),
        cam_eye,
        anchor,
    );
    assert!((projected.x - 3.5).abs() < 1e-3);
    assert!((projected.y - 5.0).abs() < 1e-3);
    assert!(projected.z.abs() < 1e-3);

    // Out-of-bounds ray clamps safely inside VAB bay limits
    let far = project_ray_to_vab_plane(
        cam_eye,
        (Vec3::new(80.0, 90.0, 0.0) - cam_eye).normalize(),
        cam_eye,
        anchor,
    );
    assert!(far.x <= 10.0 && far.x >= -10.0);
    assert!(far.y <= 28.0 && far.y >= -2.0);
    assert!(far.z <= 10.0 && far.z >= -10.0);
}

#[test]
fn reroot_to_part_preserves_3d_world_positions_of_all_parts() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Lift root slightly first so non-zero root offset is also verified under re-root
    hangar.move_root_vertical(2.0, &catalog);
    let pos_before = compute_vessel_local_positions(&hangar.blueprint);
    let undo_before = hangar.undo_stack.len();

    // Radial symmetric fins (#9, 4x) cannot become the new root
    assert!(!hangar.reroot_to_part(9, &catalog));
    // Re-rooting onto current root (#1) is a no-op returning false
    assert!(!hangar.reroot_to_part(1, &catalog));
    assert_eq!(hangar.undo_stack.len(), undo_before);

    // Re-root onto the lower booster tank (#7) deep in the stack!
    assert!(hangar.reroot_to_part(7, &catalog));
    assert_eq!(hangar.undo_stack.len(), undo_before + 1);
    assert_eq!(hangar.selected_uid, Some(7));
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    // Confirm #7 is now Root, and its old parent (#6 decoupler) is now a Top child of #7
    let new_root = hangar.blueprint.parts.iter().find(|p| p.uid == 7).unwrap();
    assert_eq!(new_root.parent_uid, None);
    assert_eq!(new_root.attach_mode, AttachMode::Root);

    let old_parent = hangar.blueprint.parts.iter().find(|p| p.uid == 6).unwrap();
    assert_eq!(old_parent.parent_uid, Some(7));
    assert_eq!(old_parent.attach_mode, AttachMode::Top);

    // Every single part in the rocket MUST stay at its exact pre-reroot 3D world position!
    let pos_after = compute_vessel_local_positions(&hangar.blueprint);
    assert_eq!(pos_before.len(), pos_after.len());
    for (uid, before) in &pos_before {
        let after = pos_after[uid];
        assert!(
            (after - *before).length() < 1e-6,
            "Part #{uid} moved during re-root: before={before:?}, after={after:?}"
        );
    }

    // Vessel builds cleanly for flight and single undo restores original pod root
    Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
    hangar.undo();
    let restored_root = hangar.blueprint.parts.iter().find(|p| p.uid == 1).unwrap();
    assert_eq!(restored_root.parent_uid, None);
    assert_eq!(restored_root.attach_mode, AttachMode::Root);
    catalog.validate_vessel(&hangar.blueprint).unwrap();
}

#[test]
fn held_rotation_deg_wraps_applies_to_attached_and_rotates_subtree_preview() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    assert_eq!(hangar.held_rotation_deg, [0.0, 0.0, 0.0]);

    // Wrap cleanly into (-180.0, 180.0] across positive & negative revolutions
    hangar.rotate_held_axis(0, 90.0);
    hangar.rotate_held_axis(0, 90.0);
    assert!((hangar.held_rotation_deg[0] - 180.0).abs() < 1e-4);
    hangar.rotate_held_axis(0, 45.0);
    assert!((hangar.held_rotation_deg[0] - (-135.0)).abs() < 1e-4);
    hangar.rotate_held_axis(1, -180.0);
    assert!((hangar.held_rotation_deg[1] - 180.0).abs() < 1e-4);
    hangar.rotate_held_axis(2, 360.0 + 15.0);
    assert!((hangar.held_rotation_deg[2] - 15.0).abs() < 1e-4);
    assert!(hangar.status_message.contains("Rot X:"));

    // Reset returns to zero cleanly
    hangar.reset_held_rotation();
    assert_eq!(hangar.held_rotation_deg, [0.0, 0.0, 0.0]);

    // Set a known 90° Y-roll and 15° X-pitch and attach a new part at a snap target
    hangar.rotate_held_axis(0, 15.0);
    hangar.rotate_held_axis(1, 90.0);
    let q = HangarState::euler_deg_to_quat([0.0, 90.0, 0.0]);
    let rotated_x = q * Vec3::X;
    assert!((rotated_x - Vec3::NEG_Z).length() < 1e-4);

    let open = hangar.open_stack_nodes(&catalog);
    let (parent_uid, attach_mode, world_pos) = open
        .iter()
        .copied()
        .find(|&(_, m, _)| m == AttachMode::Bottom)
        .expect("should have an open bottom stack node");
    let snap = SnapTarget {
        parent_uid,
        attach_mode,
        local_offset: [0.0, -2.0, 0.0],
        symmetry_count: 1,
        world_pos,
        is_stack_node: true,
    };
    hangar.attach_at_snap("tank_methalox_small", &snap, &catalog);
    let placed_uid = hangar.selected_uid.unwrap();
    let placed = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == placed_uid)
        .unwrap();
    assert_eq!(placed.local_rotation_deg, [15.0, 90.0, 0.0]);

    // Verify compute_subtree_part_transforms rotates multi-part subtree live around root
    hangar.load_preset("orbital_starter", &catalog);
    let subtree = hangar
        .grab_subtree(7, &catalog)
        .expect("lower stage #7 should grab");
    let root_pos = Vec3::new(1.0, 2.0, 3.0);
    let base_xf = compute_subtree_part_transforms(&subtree, root_pos, [0.0, 0.0, 0.0]);
    let rot_xf = compute_subtree_part_transforms(&subtree, root_pos, [0.0, 0.0, 90.0]);
    assert_eq!(base_xf.len(), subtree.parts.len());
    // Child engine (#8) hangs below #7 along -Y; rotating +90° about Z maps -Y -> +X
    let base_rel = base_xf[1].1 - root_pos;
    let rot_rel = rot_xf[1].1 - root_pos;
    let expected_rot = HangarState::euler_deg_to_quat([0.0, 0.0, 90.0]) * base_rel;
    assert!((rot_rel - expected_rot).length() < 1e-4);

    // Placing the subtree with held_rotation_deg applies rotation to the subtree root
    hangar.reset_held_rotation();
    hangar.rotate_held_axis(1, 45.0);
    let dec_snap = SnapTarget {
        parent_uid: 6,
        attach_mode: AttachMode::Bottom,
        local_offset: [0.0, -2.2, 0.0],
        symmetry_count: 1,
        world_pos: Vec3::ZERO,
        is_stack_node: true,
    };
    assert!(hangar.place_subtree_at_snap(&subtree, &dec_snap, &catalog));
    let reattached_uid = hangar.selected_uid.unwrap();
    let reattached = hangar
        .blueprint
        .parts
        .iter()
        .find(|p| p.uid == reattached_uid)
        .unwrap();
    assert_eq!(reattached.local_rotation_deg, [0.0, 45.0, 0.0]);
}

#[test]
fn subassembly_save_load_roundtrip() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);

    // Use scratch dir under ~/Projects/_tmp/v11-subasm-test/ and clean it up before & after
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/fsdf1234".into());
    let temp_dir = PathBuf::from(home).join("Projects/_tmp/v11-subasm-test");
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).expect("create temp subassembly test dir");

    // Select lower booster tank (#7: 3-part subtree with engine #8 and 4x fins #9) & give it a rotation
    let expected_root_part_id = hangar
        .blueprint
        .parts
        .iter_mut()
        .find(|p| p.uid == 7)
        .map(|p| {
            p.local_rotation_deg = [0.0, 30.0, 0.0];
            p.part_id.clone()
        })
        .expect("orbital_starter should have part #7");
    hangar.selected_uid = Some(7);

    let saved_path = hangar
        .save_selected_as_subassembly("Booster Stage Alpha", &temp_dir)
        .expect("save_selected_as_subassembly should write TOML atomically");
    assert!(saved_path.exists());
    assert_eq!(
        saved_path.file_name().and_then(|n| n.to_str()),
        Some("booster_stage_alpha.toml")
    );

    // Listing should report exact slug, display name, and part count
    let list = HangarState::list_subassemblies(&temp_dir);
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].0, "booster_stage_alpha");
    assert_eq!(list[0].1, "Booster Stage Alpha");
    assert_eq!(list[0].2, 3);

    // Load back into a ready-to-place DetachedSubtree with fresh non-colliding UIDs
    let existing_uids: std::collections::HashSet<u64> =
        hangar.blueprint.parts.iter().map(|p| p.uid).collect();
    let loaded = hangar
        .load_subassembly("booster_stage_alpha", &temp_dir)
        .expect("load_subassembly should parse saved TOML");
    assert_eq!(loaded.parts.len(), 3);
    assert_eq!(loaded.root_part_id, expected_root_part_id);
    assert_eq!(loaded.parts[0].local_rotation_deg, [0.0, 30.0, 0.0]);
    for p in &loaded.parts {
        assert!(
            !existing_uids.contains(&p.uid),
            "Loaded subassembly part UID {} must not collide with live vessel",
            p.uid
        );
    }

    // Attach loaded subassembly cleanly onto the vessel and validate with catalog
    let count_before = hangar.blueprint.parts.len();
    let open = hangar.open_stack_nodes(&catalog);
    let (parent_uid, attach_mode, world_pos) = open
        .iter()
        .copied()
        .find(|&(_, m, _)| m == AttachMode::Bottom)
        .expect("vessel should have an open bottom node");
    let snap = SnapTarget {
        parent_uid,
        attach_mode,
        local_offset: [0.0, -3.5, 0.0],
        symmetry_count: 1,
        world_pos,
        is_stack_node: true,
    };
    assert!(hangar.place_subtree_at_snap(&loaded, &snap, &catalog));
    assert_eq!(hangar.blueprint.parts.len(), count_before + 3);
    catalog.validate_vessel(&hangar.blueprint).unwrap();

    // Clean up temporary directory
    std::fs::remove_dir_all(&temp_dir).expect("clean up temp subassembly test dir");
}

#[test]
fn held_and_parked_resized_tank_ghost_keeps_its_true_size() {
    let catalog = test_catalog();
    let mut hangar = HangarState::new(&catalog);
    hangar.load_preset("orbital_starter", &catalog);
    assert!(hangar.set_part_tank_scale(7, 1.5, 2.0, &catalog));
    let h = catalog
        .part(
            &hangar
                .blueprint
                .parts
                .iter()
                .find(|p| p.uid == 7)
                .unwrap()
                .part_id,
        )
        .unwrap()
        .dimensions
        .height as f32;
    let subtree = hangar.grab_subtree(7, &catalog).expect("grab");
    let xf = compute_subtree_part_transforms(&subtree, Vec3::ZERO, [0.0; 3]);
    let mut geo = crate::scene::SceneGeometry::default();
    crate::scene::append_vab_floating_ghost_transforms(&mut geo, &catalog, &xf[..1], false, false);
    let top = geo
        .additive_vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::MIN, f32::max);
    assert!(
        (top - h).abs() < 5e-3,
        "ghost half-height {top} instead of {h}"
    );
}

#[test]
fn cancel_or_undo_unpark_restores_exact_ghost() {
    let c = test_catalog();
    let mut h = HangarState::new(&c);
    let at = Vec3::new(1.0, 2.0, -3.0);
    let sub = h.grab_subtree(7, &c).unwrap();
    let id = h.park_subtree(sub, at);
    let before = h.undo_stack.len();
    let picked = h.unpark_subtree(id).unwrap();
    h.cancel_subtree_grab(picked);
    assert_eq!(h.undo_stack.len(), before);
    assert_eq!(h.parked_subtrees[0].world_pos, at);
    let picked = h.unpark_subtree(id).unwrap();
    h.discard_subtree(picked);
    assert!(h.parked_subtrees.is_empty());
    h.undo();
    assert_eq!(h.parked_subtrees[0].id, id);
    assert_eq!(h.parked_subtrees[0].subtree.parts.len(), 3);
    h.redo();
    assert!(h.parked_subtrees.is_empty());
}

#[test]
fn stage_swap_is_bijective_and_one_undo() {
    let c = test_catalog();
    let mut h = HangarState::new(&c);
    let initial = h.blueprint.clone();
    h.swap_stage(1, 1);
    assert_eq!(h.undo_stack.len(), 1);
    for (a, b) in initial.parts.iter().zip(&h.blueprint.parts) {
        assert_eq!(
            b.stage_index,
            match a.stage_index {
                1 => 2,
                2 => 1,
                other => other,
            }
        );
    }
    h.undo();
    assert_eq!(
        h.blueprint.to_toml_string().unwrap(),
        initial.to_toml_string().unwrap()
    );
}

#[test]
fn radial_groups_propagate_to_children_and_mirror_is_separate() {
    let c = test_catalog();
    let mut h = HangarState::new(&c);
    let snap = SnapTarget {
        parent_uid: 7,
        attach_mode: AttachMode::Radial,
        local_offset: [1.4, 0., 0.4],
        symmetry_count: 7,
        world_pos: Vec3::ZERO,
        is_stack_node: false,
    };
    h.attach_at_snap("tank_rp1_radial", &snap, &c);
    let tank = h.selected_uid.unwrap();
    let nodes = h
        .open_stack_nodes(&c)
        .into_iter()
        .filter(|(id, m, _)| *id == tank && *m == AttachMode::Bottom)
        .count();
    assert_eq!(nodes, 7);
    h.attach_mode = AttachMode::Bottom;
    h.attach_part("eng_kestrel_sl", &c);
    assert_eq!(h.blueprint.parts.last().unwrap().symmetry_count, 7);
    h.selected_uid = Some(tank);
    h.set_selected_symmetry(5);
    assert_eq!(h.blueprint.parts.last().unwrap().symmetry_count, 5);
    let count = h.blueprint.parts.len();
    h.workshop.mirror = true;
    h.attach_at_snap("tank_rp1_radial", &snap, &c);
    let mirrors = &h.blueprint.parts[count..];
    assert_eq!(mirrors.len(), 2);
    assert_eq!(mirrors[0].symmetry_count, 1);
    assert_eq!(mirrors[0].local_offset[0], -mirrors[1].local_offset[0]);
    assert_eq!(mirrors[0].local_offset[2], mirrors[1].local_offset[2]);
    c.validate_vessel(&h.blueprint).unwrap();
    h.undo();
    assert_eq!(h.blueprint.parts.len(), count);
}

#[test]
fn rotated_sockets_and_drag_undo_follow_drawn_tank() {
    let c = test_catalog();
    let mut h = HangarState::new(&c);
    h.new_blank(&c);
    h.attach_mode = AttachMode::Bottom;
    h.attach_part("tank_rp1_large", &c);
    let tank = h.selected_uid.unwrap();
    let center = compute_vessel_local_positions(&h.blueprint)[&tank].as_vec3();
    h.workshop.tool = BuildTool::Rotate;
    h.begin_gizmo(tank, 2, egui::Pos2::ZERO, egui::Vec2::X);
    h.update_gizmo(egui::pos2(99.0, 0.0), true, false);
    h.end_gizmo(false);
    let point = h
        .open_stack_nodes(&c)
        .into_iter()
        .find(|&(id, m, _)| id == tank && m == AttachMode::Bottom)
        .unwrap()
        .2;
    assert!((point - center - Vec3::X * 3.1).length() < 1e-4);
    let ray = center + Vec3::X * 2. + Vec3::Z * 5.;
    assert_eq!(h.pick_part_from_ray(&c, ray, Vec3::NEG_Z), Some(tank));
    h.undo();
    assert_ne!(h.pick_part_from_ray(&c, ray, Vec3::NEG_Z), Some(tank));
    h.workshop.tool = BuildTool::Move;
    h.begin_gizmo(tank, 0, egui::Pos2::ZERO, egui::Vec2::X * 10.);
    h.update_gizmo(egui::pos2(12., 0.), true, false);
    let moved = compute_vessel_local_positions(&h.blueprint)[&tank].as_vec3();
    assert!((moved.x - center.x - 1.25).abs() < 1e-4);
    h.end_gizmo(true);
    assert_eq!(
        center,
        compute_vessel_local_positions(&h.blueprint)[&tank].as_vec3()
    );
}

#[test]
fn size_and_radial_shelf_filters_compose() {
    let c = test_catalog();
    let mut h = HangarState::new(&c);
    h.workshop.shelf = Shelf::Tanks;
    h.workshop.fit = Fit::Radial;
    h.workshop.diameter = 2;
    let parts = h.workshop_parts(&c);
    assert!(parts.iter().any(|d| d.id == "tank_rp1_radial"));
    assert!(parts
        .iter()
        .all(|d| Workshop::size_class(d.dimensions.max_radius() * 2.) == 2));
    h.workshop.remember("tank_rp1_radial");
    h.workshop.shelf = Shelf::Recent;
    assert_eq!(h.workshop_parts(&c).len(), 1);
}
