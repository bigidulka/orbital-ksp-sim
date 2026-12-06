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
        .park_new_part("tank_methalox_small", 1, Vec3::new(-4.0, 3.0, 0.0), &catalog)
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

    // Two undos: first reverts re-attach, second reverts original detach -> restores full rocket
    hangar.undo();
    assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
    hangar.undo();
    assert_eq!(hangar.blueprint.parts.len(), orig_count);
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
