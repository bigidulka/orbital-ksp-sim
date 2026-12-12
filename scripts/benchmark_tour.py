import argparse
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess as sp
import time

parser = argparse.ArgumentParser(
    description="Measure Orbital in a clean working directory"
)
modes = parser.add_mutually_exclusive_group()
modes.add_argument(
    "--reentry",
    action="store_true",
    help="Measure entry and capture wind, vapor and vacuum comparisons",
)
modes.add_argument(
    "--steady",
    action="store_true",
    help="Run the hangar, pad and orbit for 60 s each instead of three tours",
)
args = parser.parse_args()
D = pathlib.Path.cwd()
P = pathlib.Path(__file__).resolve().parents[1]
if any(D.iterdir()):
    raise RuntimeError("Run in an empty scratch directory")
exe = P / "target/release/sim_app"
sock = str(D / "gui.sock")
os.environ["WINIT_X11_SCALE_FACTOR"] = "2"
os.environ.pop("WAYLAND_DISPLAY", None)
for section in ["career", "bodies", "parts", "vessels"]:
    if (P / "data" / section).is_dir():
        shutil.copytree(P / "data" / section, D / "data" / section, dirs_exist_ok=True)
shutil.copy(P / "data/resources.toml", D / "data/resources.toml")


def send(cmd):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(12)
        s.connect(sock)
        s.sendall((cmd + "\n").encode())
        reply = json.loads(s.makefile().readline())
        assert reply["ok"], (cmd, reply)
        if not cmd.startswith("screenshot"):
            print(cmd, str(reply)[:275], flush=True)
        return reply


def shot(title):
    name = D / (title + ".png")
    send("screenshot " + str(name))
    for _ in range(90):
        time.sleep(0.1)
        if name.exists() and name.read_bytes()[-8:-4] == b"IEND":
            print(title, struct.unpack(">II", name.read_bytes()[16:24]), flush=True)
            sp.run(
                ["magick", str(name), "-resize", "960x", str(D / (title + "-s.jpg"))],
                check=True,
            )
            return
    raise RuntimeError("Screenshot failed")


with pathlib.Path("app.log").open("w") as log:
    p = sp.Popen(
        [exe, "--no-vsync", "--ctl-sock", sock],
        stdout=log,
        stderr=sp.STDOUT,
    )
try:
    for _ in range(150):
        if p.poll() is not None:
            raise RuntimeError("GUI closed")
        if pathlib.Path(sock).exists():
            break
        time.sleep(0.1)
    if args.reentry:
        time.sleep(2)
        results = []
        for k in range(3):
            send("start_scene reentry")
            send("cam 1.571 0.1 22 0")
            time.sleep(1.0)
            live = send("state")
            assert not live["paused"]
            first = live["flight"]
            send("benchmark start")
            time.sleep(6)
            report = send("benchmark stop")
            last = send("state")["flight"]
            for key in [
                "mach",
                "q_pa",
                "alt_m",
                "heat_flux_w_m2",
                "part_count",
                "destroyed",
                "met_s",
            ]:
                report[key] = [first[key], last[key]]
            print("measurement", k, report)
            assert (
                report["frames"] > 0
                and first["mach"] > 4.0
                and first["heat_flux_w_m2"] > 22000
            )
            assert last["met_s"] > first["met_s"]
            results.append(report)
            (D / "results.json").write_text(json.dumps(results, indent=2))
        send("start_scene hangar")
        send("quality balanced")

        def frame(name):
            state = send("state")["flight"]
            print(
                name,
                {
                    k: state[k]
                    for k in [
                        "met_s",
                        "alt_m",
                        "mach",
                        "q_pa",
                        "heat_flux_w_m2",
                        "part_count",
                        "destroyed",
                    ]
                },
            )
            if name == "vacuum":
                assert state["heat_flux_w_m2"] == 0 and state["q_pa"] == 0
            if name == "vapour":
                assert 0.85 < state["mach"] < 1.3
            shot(name)

        send("demo seek 80.4")
        time.sleep(0.65)
        frame("pod")
        send("demo stop")
        send("start_scene reentry")
        send("pause on")
        send("cam 1.571 0.1 22 0")
        time.sleep(0.2)
        frame("full")
        send("cam 2.75 0.3 20 0")
        time.sleep(0.12)
        frame("aft")
        send("teleport_reentry terran 3 510")
        send("cam 1.571 0.1 25 0")
        send("step 0.1")
        frame("vapour")
        send("teleport_orbit selene 80")
        send("step 0.15")
        frame("vacuum")
    elif args.steady:
        results = []
        for scene in ["hangar", "pad", "orbit"]:
            if scene != "hangar":
                send("start_scene " + scene)
            time.sleep(6)
            initial = send("state")
            send("benchmark start")
            time.sleep(60)
            row = send("benchmark stop")
            assert row["frames"] > 0
            final = send("state")
            assert initial["scene"] == final["scene"]
            row["name"] = scene
            results.append(row)
            (D / "results.json").write_text(json.dumps(results, indent=2))
            shot(scene)
    else:
        time.sleep(6)
        base = send("state")
        shot("editor")
        results = []
        for k in range(3):
            send("demo start")
            t0 = time.monotonic()

            def at(seconds, t0=t0):
                time.sleep(max(0.0, seconds - (time.monotonic() - t0)))

            at(12)
            send("benchmark start")
            at(72)
            row = send("benchmark stop")
            assert row["frames"] > 0
            at(91)
            after = send("state")
            for key in ["scene", "career", "vab", "flight"]:
                assert base[key] == after[key], (k, key)
            results.append(row)
            (D / "results.json").write_text(json.dumps(results, indent=2))
        for t in (3, 17, 26, 38, 48, 59, 71, 81, 88):
            send("demo seek " + str(t))
            time.sleep(1.05)
            shot("view" + str(t))
        send("demo stop")
finally:
    if p.poll() is None:
        try:
            send("quit")
            p.wait(timeout=10)
        except (OSError, sp.TimeoutExpired, ValueError, AssertionError):
            p.terminate()
            p.wait(timeout=5)
    print("exit", p.returncode, flush=True)
