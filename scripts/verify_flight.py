#!/usr/bin/env python3
"""Exercise the release binary with private copies of content, never player's saves."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import tomllib

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "work", type=Path, help="Existing parent for an isolated test session"
)
parser.add_argument("--binary", type=Path, default=root / "target/release/sim_app")
parser.add_argument(
    "--stress",
    action="store_true",
    help="Include large synthetic vessels and a 30-craft world",
)
args = parser.parse_args()
binary = args.binary.resolve()


def play(*commands, scene="hangar", reject=()):
    r = subprocess.run(
        [binary, "headless", "--start-scene", scene, *commands],
        cwd=folder,
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    )
    rows = [json.loads(line) for line in r.stdout.splitlines()]
    assert len(rows) == len(commands), (commands, r.returncode)
    for cmd, v in zip(commands, rows):
        assert v["ok"] == (cmd not in reject), (cmd, v)
    assert (r.returncode == 0) == (not reject), r.returncode
    return rows


with tempfile.TemporaryDirectory(dir=args.work) as folder:
    data = Path(folder) / "data"
    shutil.copytree(root / "data", data, ignore=shutil.ignore_patterns("saves"))
    r = play(
        "plan_moon selene",
        "spawn_station",
        "fleet",
        "quicksave",
        "quickload",
        "fleet",
        "switch_vessel 2",
        "switch_vessel 1",
        "state",
        "save_slot mission",
        scene="orbit",
    )
    assert r[2] == r[5] and r[5]["target"] == 2
    assert r[8]["flight"]["maneuver_dv"] == r[0]["dv_m_s"]
    r = play(
        "load_slot mission",
        "state",
        "scene hangar",
        "launch",
        "fleet",
        "step 1",
        "fleet",
    )
    assert r[1]["flight"]["maneuver_dv"] > 800 and len(r[4]["vessels"]) == 3
    assert r[4]["vessels"][0]["position"] != r[6]["vessels"][0]["position"]
    print("Station, target, maneuver, second launch and background motion OK")
    r = play("state", "eva", "fleet", "quicksave", scene="orbit")
    s = play(
        "quickload", "fleet", "eva", "dock", "board", "state", reject=("eva", "dock")
    )
    assert (
        s[1] == r[2] and s[-1]["flight"]["part_count"] == r[0]["flight"]["part_count"]
    )
    assert s[-1]["flight"]["vessel_count"] == 1
    print("EVA reload, no nested EVA or suit docking, cabin return OK")
    angles = []
    for a in (0, 90):
        r = play(
            "vab_new pod_mk1",
            "vab_attach tank_rp1_large bottom 1",
            f"vab_rotate 0 {a}",
            "vab_attach eng_kestrel_sl bottom 2",
            "launch",
            "stage",
            "throttle 1",
            "step 4",
            "state",
        )
        angles.append(r[-1]["flight"]["alt_m"])
    assert angles[0] > angles[1] + 20, angles
    print("Engine 0 and 90 degrees, altitude after 4 s", angles)
    for t in (2, 15, 25, 36, 47, 58, 70, 80, 87):
        r = play(
            "spawn_station",
            "fleet",
            f"demo seek {t}",
            "demo take",
            "demo stop",
            "fleet",
            scene="orbit",
        )
        assert r[1] == r[-1], t
    print("All 9 scene takeovers restore original fleet")
    parts = sum(
        len(tomllib.loads(p.read_text())["parts"])
        for p in (data / "parts").glob("*.toml")
    )
    craft = list((data / "vessels").glob("*.toml"))
    assert len(craft) >= 12 and parts >= 75
    for p in craft:
        r = play(
            "vab_preset " + p.stem,
            "launch",
            "step 0.5",
            "state",
            "save_slot craft",
            "load_slot craft",
            "state",
        )
        assert r[3]["flight"]["part_count"] == r[-1]["flight"]["part_count"] > 0
        assert not r[-1]["flight"]["destroyed"], p.name
    print(
        parts, "part definitions and", len(craft), "loaded vehicles, pad and reload OK"
    )
    r = play("launch", "stage", "step 1", "quicksave")
    r = play("quickload", "revert pad", "state", "revert vab", "state")
    assert r[2]["flight"]["landed"] and r[4]["flight"] is None
    r = play(
        "queue_burn 30 55 0 0",
        "queue_burn 240 25 0 0",
        "save_slot burns",
        scene="orbit",
    )
    r = play("load_slot burns", "state", "next_burn", "state")
    assert (
        r[1]["flight"]["maneuver_dv"] == 55.0 and r[-1]["flight"]["maneuver_dv"] == 25.0
    )
    print("Prelaunch checkpoint and burn queue restored across sessions")
    r = play(
        "state",
        "career_mode career",
        "state",
        "vab_preset lark_survey",
        "launch",
        "state",
        "recover",
        "state",
        "career_mode sandbox",
        "state",
    )
    assert r[2]["career"]["funds"] > r[7]["career"]["funds"] > r[5]["career"]["funds"]
    assert r[0]["career"] == r[-1]["career"]
    r = play(
        "career_mode career",
        "vab_preset orbital_starter",
        "launch",
        "state",
        reject=("launch",),
    )
    assert r[-1]["flight"] is None
    print("Career pricing, bounded recovery, sandbox separation and tech checks OK")
    r = play(
        "career_mode sandbox",
        "vab_preset moon_lander_demo",
        "launch",
        "eva",
        "sample",
        "eva_flag Base",
        "save_slot rocks",
    )
    r = play("load_slot rocks", "board", "analyze_samples", "state")
    assert r[-1]["career"]["flags_count"] == 1 and r[-1]["career"]["science"] > 0
    print("Surface expedition and analysis after restart OK")
    # Keep the contour, numerical shading and saved copy order in sync.
    play(
        "save_slot incoming",
        "step 2",
        "save_slot turning",
        "teleport_orbit selene 80",
        "step 0.1",
        "save_slot vacuum",
        scene="reentry",
    )

    def saved_loads(slot):
        contents = tomllib.loads((data / "saves" / f"flight_{slot}.toml").read_text())
        return {
            p["uid"]: p["flow_exposure"][: max(1, p["symmetry_count"])]
            for p in contents["vessel"]["parts"]
        }

    before, after = saved_loads("incoming"), saved_loads("turning")
    fin = next(uid for uid, values in before.items() if len(values) == 4)
    assert (
        max(before[fin]) - min(before[fin]) > 0.05
        and max(after[fin]) - min(after[fin]) > 0.05
    )
    assert min(range(4), key=before[fin].__getitem__) != min(
        range(4), key=after[fin].__getitem__
    )
    assert all(v == 0 for values in saved_loads("vacuum").values() for v in values)
    play("load_slot turning", "save_slot continued")
    assert saved_loads("continued") == after
    print(
        "Exposure for four fins at +0 s and +2 s, and vacuum reload checks",
        before[fin],
        after[fin],
    )

    if args.stress:
        import time

        for size in (100, 500, 1000):
            p = data / "vessels" / "stress.toml"
            text = 'name = "Long spine"\ndescription = "Synthetic integration load"\ntarget_body_id = "terran"\n'
            for i in range(size):
                text += f"\n[[parts]]\nuid = {i + 1}\n"
                if i == 0:
                    text += 'part_id = "probe_micro"\nattach_mode = "Root"\nlocal_offset = [0.0,0.0,0.0]\n'
                else:
                    text += f'part_id = "battery_250"\nparent_uid = {i}\nattach_mode = "Bottom"\nlocal_offset = [0.0,-0.26,0.0]\n'
                text += "stage_index = 0\nsymmetry_count = 1\nfuel_fill_ratio = 1.0\n"
            p.write_text(text)
            start = time.monotonic()
            rows = play(
                "vab_preset stress",
                "launch",
                "step 1",
                "state",
                "save_slot loadtest",
                "load_slot loadtest",
                "state",
            )
            assert (
                rows[-1]["flight"]["part_count"]
                == size
                == rows[3]["flight"]["part_count"]
            )
            assert not rows[-1]["flight"]["destroyed"]
            print(
                "Synthetic spine:",
                size,
                "parts, 1 s pad simulation + save/reload,",
                round(time.monotonic() - start, 3),
                "s",
            )
        r = play(
            *[f"spawn_station {140 + i} {i * 0.17}" for i in range(29)],
            "step 5",
            "save_slot fleet30",
            "load_slot fleet30",
            "fleet",
            scene="orbit",
        )
        assert len({v["id"] for v in r[-1]["vessels"]}) == 30
        print("30 orbiting vehicles, 5 s + save and reload OK")
