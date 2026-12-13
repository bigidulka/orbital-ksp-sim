"""B03/B04. Run in a private X display using a real 1360 x 840 game window.

python scripts/verify_frame_clock.py OUT --binary target/release/sim_app
Requires Pillow. All commands, captures and saves use verify_v15.Session.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics
import time

from PIL import Image, ImageChops, ImageDraw, ImageStat

from verify_v15 import Session, save, private_display


WINDOW = 1360, 840
# Original western view in Q6 and an eastward view of the same drifting banks.
Q6 = "cam 0.35 0.05 159 0"
EAST = "cam 2.86 0.00 159 0"
LOOK = ["hud cinematic", "quality native", "graphics 4 on on 0.70"]
OMEGA = [1.6151, 1.8212, 2.4208, 2.9380]
ROOT = Path(__file__).resolve().parents[1]


def capture(q, name, keep=False):
    path = q.shot(name)
    with Image.open(path) as raw:
        assert raw.size == WINDOW, (name, raw.size, WINDOW)
        image = raw.convert("RGB")
    if not keep:
        path.unlink()  # only this disposable Session capture
    assert max(ImageStat.Stat(image).stddev) > 4, ("Blank frame", name)
    return image


def coord(particle):
    return tuple(x * d for x, d in zip(particle["uv"], WINDOW))


def crop(image, xy, radius):
    x, y = map(round, xy)
    return image.crop((x-radius, y-radius, x+radius, y+radius))


def mean_diff(a, b):
    return statistics.mean(ImageStat.Stat(ImageChops.difference(a, b)).mean)


def track(a, b, xy, radius):
    """Estimate integer image displacement independently of the projected marker."""
    template = crop(a, xy, radius).convert("L")
    search = crop(b, xy, radius + 4).convert("L")
    scores = []
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            u, v = 4+dx, 4+dy
            patch = search.crop((u, v, u+2*radius, v+2*radius))
            scores.append((mean_diff(template, patch), dx*dx+dy*dy, dx, dy))
    cost, _, dx, dy = min(scores)
    return [dx, dy], cost


def pick_cloud(image, probe):
    # The particle index and seed come from the render list. Pick once, away
    # from the tower, HUD, horizon and edge, then never re-select on a cut.
    choices = []
    for p in probe["clouds"]:
        x, y = coord(p)
        r = min(45, round(p["radius_v"] * WINDOW[1]))
        if r < 8 or not (65 < x < 1295 and 65 < y < 410-r and abs(x-680) > 165):
            continue
        patch = crop(image, (x, y), r)
        contrast = ImageStat.Stat(patch.convert("L")).stddev[0]
        if contrast > 2:
            choices.append((contrast * math.sqrt(r), p["id"], r))
    assert choices, ("No resolved, contrasting sky cloud", len(probe["clouds"]))
    _, key, radius = max(choices)
    return key, radius


def point(row, key):
    return next(p for p in row["clouds"] if p["id"] == key)


def phase_error(a, b):
    # Unwrap each short step on its own. This is the f32 phase vector sent
    # to the water shader, checked against an independent f64 integration.
    dt = b["met_s"] - a["met_s"]
    assert abs(dt-.2) < 1e-4, dt
    x, y = a["wave_phase_rad"], b["wave_phase_rad"]
    assert len(x) == len(y) == 4
    return max(abs(math.remainder(v-u-w*dt, math.tau)) for u, v, w in zip(x, y, OMEGA))


def probe(q, target):
    row = q.send("clock_probe")
    assert abs(row["met_s"]-target) < .001, (row["met_s"], target)
    return row


def verify_edge(q, edge):
    q.do("pause on", "load_slot day", "pause on", *LOOK, EAST)
    start = q.send("state")["flight"]
    assert start["landed"] and not start["destroyed"]
    assert q.send("warp 7")["warp_factor"] > 1
    q.do(f"step {edge-1.1-start['met_s']:.9f}", "warp_reset")
    time.sleep(5 if edge == 4096 else 1)  # atlas, MSAA targets, cinematic hint
    rows, pics, q6 = [], [], []
    for i in range(12):
        if i:
            q.send("step 0.2")
        if i == 5:
            q.send("quicksave")
        rows.append(probe(q, edge-1.1+i*.2))
        pics.append(capture(q, f"{edge}-east-{i:02}", keep=i in (5, 6)))
        if i in (5, 6):
            q.send(Q6)
            q6.append(capture(q, f"{edge}-Q6-{i:02}", keep=True))
            q.send(EAST)
    key, radius = pick_cloud(pics[0], rows[0])
    positions = [coord(point(r, key)) for r in rows]
    seed = point(rows[0], key)["seed"]
    assert all(point(r, key)["seed"] == seed for r in rows)
    sheet = Image.new("RGB", (4*144, 3*144))
    for i, (xy, image) in enumerate(zip(positions, pics)):
        tile = crop(image, xy, 72)
        draw = ImageDraw.Draw(tile)
        draw.ellipse((72-radius, 72-radius, 72+radius, 72+radius), outline="yellow")
        draw.text((3, 3), f"{rows[i]['met_s']:.2f}", fill="white", stroke_width=1, stroke_fill="black")
        sheet.paste(tile, ((i % 4)*144, (i // 4)*144))
    sheet.save(q.path/f"{edge}-cloud.png")
    steps = []
    for i in range(11):
        shift, cost = track(pics[i], pics[i+1], positions[i], radius)
        steps.append(dict(
            projected_px=math.dist(positions[i], positions[i+1]),
            tracked_xy=shift, tracked_px=math.hypot(*shift), patch_mae=cost,
            phase_error_rad=phase_error(rows[i], rows[i+1]),
        ))
    deltas = {}
    for field in ("projected_px", "tracked_px"):
        med = statistics.median(x[field] for j, x in enumerate(steps) if j != 5)
        deltas[field] = abs(steps[5][field]-med)

    # The controller's quickload and keyboard F9 both use load_slot.
    q.do("quickload", "pause on", *LOOK, EAST)
    time.sleep(.5)
    loaded = probe(q, edge-.1)
    restored = capture(q, f"{edge}-f9")
    time.sleep(.25)
    paused = probe(q, edge-.1)
    frozen = capture(q, f"{edge}-paused")
    paused_shift = math.dist(coord(point(loaded, key)), coord(point(paused, key)))
    pause_mae = mean_diff(crop(restored, positions[5], radius), crop(frozen, positions[5], radius))
    reload_mae = mean_diff(crop(restored, positions[5], radius), crop(pics[5], positions[5], radius))

    assert q.send("warp 7")["warp_factor"] > 1.
    q.send("play_for 0.2")
    deadline = time.monotonic()+15
    while not q.send("state")["paused"]:
        assert time.monotonic() < deadline, "Warp failed to stop"
        time.sleep(.025)
    q.send("warp_reset")
    warped = probe(q, edge+.1)
    warped_pic = capture(q, f"{edge}-warped")
    warp_mae = mean_diff(crop(warped_pic, positions[6], radius), crop(pics[6], positions[6], radius))
    warp_shift = math.dist(coord(point(warped, key)), positions[6])
    warp_error = phase_error(loaded, warped)
    sky = (40, 100, 1320, 280)
    sky_mae = mean_diff(q6[0].crop(sky), q6[1].crop(sky))
    row = dict(edge=edge, window=WINDOW, id=key, seed=seed, radius_px=radius,
               met_s=[r["met_s"] for r in rows], centers_px=positions, steps=steps,
               deviation_from_10_neighbors_px=deltas, q6_sky_mae=sky_mae,
               paused_shift_px=paused_shift, paused_cloud_mae=pause_mae,
               quickload_cloud_mae=reload_mae, warp_cloud_mae=warp_mae,
               warp_shift_px=warp_shift, warp_phase_error_rad=warp_error)
    save(q.path/f"{edge}-clock.json", row)
    assert max(deltas.values()) <= 2., deltas
    assert max(warp_error, *(s["phase_error_rad"] for s in steps)) < .01
    assert paused_shift == 0 and pause_mae == 0, (paused_shift, pause_mae)
    assert loaded["wave_phase_rad"] == paused["wave_phase_rad"] == rows[5]["wave_phase_rad"]
    assert math.dist(coord(point(loaded, key)), positions[5]) <= .01
    assert warp_shift <= 2 and max(reload_mae, warp_mae) < 2., row
    assert sky_mae < 2., sky_mae
    print(f"B03 {edge}: cloud {key}, median deviations {deltas}, warp {warp_error:.7g} rad", flush=True)


def select(q, heavy):
    if heavy:
        q.do("load_slot heavy", "pause on", "cam 0.35 0.05 159 0")
    else:
        q.do("scene hangar", "vab_new pod_mk1", "cam 0.35 0.05 159 0")


def verified_report(q):
    row = q.send("benchmark stop")
    window = row["window"]
    deadline = time.monotonic()+5.
    while row["gpu"]["pending"] and time.monotonic() < deadline:
        time.sleep(.09)
        row = q.send("benchmark report")
        assert window == row["window"], (window, row["window"])
    n = row["frames"]
    assert n >= 12 and window["last_frame"]-window["first_frame"]+1 == n
    assert not window["recording"] and window["excluded_over_cap"] == 0
    gpu = row["gpu"]
    reasons = ("pending", "no_paint", "ring_full", "unavailable", "overflow")
    assert gpu["samples"] + sum(gpu[k] for k in reasons) == n
    assert gpu["samples"] > 0 and gpu["late_over_2_frames"] <= gpu["samples"]
    metrics = row["metrics"]
    for name in ("physics_us", "prepare_us", "ui_us", "cpu_upload_us", "gpu_upload_us",
                 "gpu_shadow_us", "gpu_opaque_us", "gpu_transparent_us", "gpu_post_us",
                 "gpu_total_us", "gpu_delay_frames", "terrain_triangles", "quality_level"):
        d = metrics[name]
        assert d["n"]+d["missing"] == n and d["n"] > 0, (name, d)
        assert 0 <= d["p50"] <= d["p95"] <= d["p99"], (name, d)
        if name.startswith("gpu_"):
            assert d["n"] == gpu["samples"], (name, d)
        elif name != "cpu_upload_us":
            assert d["n"] == n, (name, d)
    assert metrics["gpu_total_us"]["p95"] > 0
    return row


def verify_passes(q):
    q.do("pause on", *LOOK)
    reports = {}
    for order in [(True, False), (False, True)]:
        label = "heavy-first" if order[0] else "light-first"
        select(q, order[0])
        time.sleep(.45)
        q.send("benchmark start")
        time.sleep(1.7)
        first = q.send("benchmark report")
        assert (first["metrics"]["terrain_triangles"]["p50"] > 0) == order[0]
        select(q, order[1])
        time.sleep(1.7)
        full = verified_report(q)
        assert first["window"]["first_frame"] == full["window"]["first_frame"]
        assert full["frames"] > first["frames"]
        # A previous heavy scene must not pollute a light-only sample.
        assert full["metrics"]["terrain_triangles"]["p99"] > 0
        if reports:
            assert full["window"]["first_frame"] > reports["heavy-first"]["full"]["window"]["last_frame"]
        reports[label] = dict(first=first, full=full)
        save(q.path/"passes.json", reports)
        print(f"B04 {label}: {full['frames']} frames, {full['gpu']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT/"target/release/sim_app")
    parser.add_argument("--case", choices=["all", "clock", "passes"], default="all")
    args = parser.parse_args()
    q = Session(args.out, args.binary)
    q.batch("vab_preset orbital_starter", "launch", "save_slot day")
    q.batch("vab_preset polyus_ix", "launch", "save_slot heavy")
    with private_display(), q:
        if args.case != "passes":
            for edge in (4096, 8192):
                verify_edge(q, edge)
        if args.case != "clock":
            verify_passes(q)
    assert sum(p.stat().st_size for p in q.path.rglob("*") if p.is_file()) < 80*1024*1024


if __name__ == "__main__":
    main()
