"""V15 acceptance harness. Every run gets private data, never real saves."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BURN = ['queue_burn 6 55 0 0', 'auto_burn on', 'spawn_station', 'switch_vessel 2']
ROCKETS = ('orbital_starter sounding_hop lark_survey mica_relay moraine_scout '
           'haven_station dawn_ferry cirrus_observer moon_lander_demo selene_return '
           'heavy_ssto_demo starship_heavy_2stage polyus_ix').split()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def private_display(geometry='1490x945'):
    # A nested X server isolates real input from the owner's desktop.
    import os
    import select
    r, w = os.pipe()
    prior = os.environ.get('DISPLAY')
    x = sp.Popen(['Xwayland','-displayfd',str(w),'-geometry',geometry,
                          '-nolisten','tcp','-noreset'],pass_fds=[w])
    os.close(w)
    try:
        assert select.select([r], [], [], 15)[0]
        display = os.read(r, 20).strip().decode()
        assert display.isdigit() and prior != ':'+display
        os.environ['DISPLAY'] = ':'+display
        yield
    finally:
        if prior is not None:
            os.environ['DISPLAY'] = prior
        else:
            os.environ.pop('DISPLAY', None)
        os.close(r)
        x.terminate()
        x.wait(timeout=10)


class Session:
    def __init__(self, path, binary):
        self.path = path.resolve()
        self.path.mkdir(exist_ok=False, parents=True)
        self.binary = binary.resolve()
        self.data = self.path / 'data'
        self.saves = self.data / 'saves'
        shutil.copytree(ROOT/'data', self.data,
                        ignore=shutil.ignore_patterns('saves', 'subassemblies'))
        self.saves.mkdir()
        self.log = self.path / 'commands.jsonl'
        self.sock = self.path / 'ctl.sock'

    def record(self, cmd, row):
        with self.log.open('a') as f:
            f.write(json.dumps([cmd, row], ensure_ascii=False) + '\n')

    def batch(self, *commands, scene='hangar', reject=()):
        p = sp.run([self.binary, 'headless', '--start-scene', scene, *commands],
                   cwd=self.path, capture_output=True, timeout=100, text=True)
        rows = [json.loads(s) for s in p.stdout.splitlines()]
        assert len(rows) == len(commands), (p.stderr[-500:], p.returncode)
        for index, (cmd, row) in enumerate(zip(commands, rows)):
            self.record(cmd, row)
            assert row['ok'] == (cmd not in reject and index not in reject), (cmd, row)
        assert bool(p.returncode) == bool(reject)
        return rows

    def send(self, cmd, ok=True):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(30)
            s.connect(str(self.sock))
            s.sendall((cmd + '\n').encode())
            row = json.loads(s.makefile().readline())
        self.record(cmd, row)
        assert row['ok'] == ok, (cmd, row)
        return row

    def do(self, *commands):
        return [self.send(cmd) for cmd in commands]

    def __enter__(self):
        env = dict(os.environ, WINIT_X11_SCALE_FACTOR='1')
        env.pop('WAYLAND_DISPLAY', None)
        with (self.path/'game.log').open('a') as f:
            self.child = sp.Popen([self.binary, '--no-vsync', '--ctl-sock', self.sock],
                                  cwd=self.path, stdout=f, stderr=sp.STDOUT, env=env)
        for _ in range(300):
            if self.child.poll() is not None:
                raise RuntimeError('GUI closed, see ' + str(self.path/'game.log'))
            if self.sock.exists():
                return self
            time.sleep(.05)
        self.child.terminate()
        raise TimeoutError('No socket')

    def __exit__(self, *_):
        try:
            if self.child.poll() is None:
                self.send('quit')
            assert self.child.wait(timeout=10) == 0
        finally:
            if self.child.poll() is None:
                self.child.terminate()
                self.child.wait(timeout=10)

    def shot(self, key):
        p = self.path / (key + '.png')
        assert not p.exists()
        self.send('screenshot ' + str(p))
        for _ in range(180):
            if p.exists() and p.stat().st_size > 32:
                with p.open('rb') as f:
                    f.seek(-8, 2)
                    if f.read(4) == b'IEND':
                        return p
            time.sleep(.04)
        raise TimeoutError(str(p))

    def slot(self, key):
        return self.saves / ('flight_' + key + '.toml')

    def read(self, key):
        return tomllib.loads(self.slot(key).read_text())


def rockets(test, before=None):
    rows = {}
    for key in ROCKETS:
        run = test.batch('vab_preset ' + key, 'launch', 'state', 'throttle 1',
                         'stage', 'sas hold', 'step 4', 'state', 'save_slot ascent',
                         'load_slot ascent', 'state')
        start, end, resumed = (run[i]['flight'] for i in (2, 7, 10))
        assert not end['landed'] and not end['destroyed'] and end['alt_m'] > start['alt_m']
        assert end['part_count'] == resumed['part_count'] and end['thrust_n'] > 0
        for field in ('alt_m', 'met_s', 'orbital_speed_m_s', 'part_count', 'destroyed'):
            if field in end:
                assert end[field] == resumed[field], (key, field)
        rows[key] = dict(start=start, end=end, reloaded=resumed)
    save(test.path/'telemetry.json', rows)
    if before:
        reference = json.loads(before.read_text())
        for key in ROCKETS:
            for field, value in reference[key]['end'].items():
                assert rows[key]['end'][field] == value, (key, field, value, rows[key]['end'][field])
    print('13 launches and reloads OK', flush=True)


def baseline(session):
    q = session('old-orbit')
    q.batch('career_mode career', 'state', 'step 1', 'state', scene='orbit')
    q = session('old-pad')
    q.batch('vab_preset polyus_ix', 'launch', 'career_mode career', 'step 1',
            'state', 'revert pad', reject=['revert pad'])
    q = session('old-probe')
    q.batch('vab_preset mica_relay', 'launch', 'plant_flag Demo', 'state',
            'eva_flag Demo2', reject=['eva_flag Demo2'])
    q = session('old-burn')
    q.batch(*BURN, 'step 9.25', 'state', 'fleet', 'save_slot end',
            'switch_vessel 1', 'state', scene='orbit')
    with session('old-window') as q:
        q.do('quality native','graphics 4 on on 0.70','vab_preset polyus_ix')
        time.sleep(1)
        q.shot('hangar')
        q.do('launch', 'pause on', 'hud cinematic', 'warp 7', 'step 4095.9',
             'warp_reset','cam 0.35 0.05 159 0', 'state')
        time.sleep(1)
        q.shot('time-a')
        q.do('step 0.2', 'state')
        q.shot('time-b')
        q.do('start_scene orbit', 'pause on', *BURN, 'state', 'fleet', 'pause off')
        time.sleep(9.25)
        q.do('pause on', 'state', 'fleet', 'save_slot end', 'hud full')
        q.shot('burn')
        q.do('settings on', 'benchmark start')
        time.sleep(2)
        q.shot('settings')
        q.send('benchmark stop')
    print('Baseline captured', flush=True)


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def parity(session):
    """Stop the live game by MET, not by sleeping for an assumed frame count."""
    from PIL import Image, ImageStat
    source = session('orbit-source')
    source.batch('save_slot initial', scene='orbit')
    initial = source.slot('initial')
    snapshots, pictures, events, states = {}, [], {}, {}
    tail = ['state', 'events', 'fleet', 'save_slot final']
    for name in ['command', 'split', 'window-1', 'window-2']:
        q = session(name)
        shutil.copyfile(initial, q.slot('initial'))
        init = ['load_slot initial', *BURN]
        if name.startswith('window'):
            with q:
                camera = 'cam 2.04 0.42 160 1'
                settings = ['quality native', 'graphics 4 on on 0.70', 'hud cinematic', camera]
                q.do('pause on', *init, *settings, 'play_for 9.25')
                deadline = time.monotonic() + 40
                while not q.send('state')['paused']:
                    assert time.monotonic() < deadline
                    time.sleep(.15)
                results = q.do(*tail)
                # Allow asynchronous atlas generation and the F2 hint to settle.
                time.sleep(1.5)
                q.send(camera)
                pic = q.shot('orbit')
                img = Image.open(pic).convert('RGB')
                assert img.size == (1360,840), img.size
                assert max(ImageStat.Stat(img).stddev) > 5
                q.do('save_slot frozen')
                assert q.read('frozen') == q.read('final')
                pictures.append(img)
                save(q.path/'scene.json', dict(
                    schema=1, name='orbital-handover', revision=sha(q.binary),
                    input_sha256=sha(initial), world_sha256=digest(q.read('final')),
                    blueprint_sha256=sha(q.data/'vessels/orbital_starter.toml'),
                    camera=camera, controls=settings, sequence=init + ['play_for 9.25'],
                    dimensions=img.size, image_sha256=sha(pic), met=results[0]['flight']['met_s'],
                    weather=q.read('final')['fleet']['physics'],
                    seed='deterministic procedural terrain and MET, no external RNG',
                    telemetry=results[0], events=results[1]))
        else:
            steps = ['step 9.25'] if name == 'command' else ['step 0.016666666666666666'] * 555
            results = q.batch(*init, *steps, *tail)[-4:]
        snapshots[name] = q.read('final')
        states[name], events[name] = results[0]['flight'], results[1]
        assert results[2]['active'] == 1 and (states[name]['maneuver_dv'] or 0.) < 1.
        assert any(e['kind'] == 'ManeuverHandover' and e['vessel'] == 1
                   for e in events[name]['events'])
    from PIL import ImageChops
    difference = ImageStat.Stat(ImageChops.difference(*pictures))
    save(source.path/'parity.json', dict(world={k:digest(x) for k,x in snapshots.items()},
                                      events=events, telemetry=states, mean_pixel_delta=difference.mean))
    for k in snapshots:
        assert snapshots[k] == snapshots['command'], ('world', k)
        assert events[k] == events['command'] and states[k] == states['command'], ('telemetry', k)
    assert max(difference.mean) < 1., difference.mean
    landing = session('transient')
    run = landing.batch('career_mode career', 'vab_preset lark_survey', 'launch',
                        'stage', 'throttle 1', 'sas hold', 'step 900', 'state', 'save_slot touchdown')
    assert run[-2]['flight']['landed'] and run[-2]['flight']['alt_m'] < 500
    awards = {c['id'] for c in landing.read('touchdown')['career']['contracts'] if c['completed']}
    assert {'first_launch','escape_atmo'} <= awards, awards
    print('Two real-time window flights, command and 555 steps agree', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT/'target/release/sim_app')
    parser.add_argument('--before', type=Path)
    parser.add_argument('case', choices=['baseline','rockets','parity'])
    opts = parser.parse_args()
    def session(name):
        return Session(opts.out/name, opts.binary)
    if opts.case == 'parity':
        with private_display():
            parity(session)
    if opts.case == 'baseline':
        baseline(session)
    if opts.case in ('baseline','rockets'):
        rockets(session('rockets'), opts.before)


if __name__ == '__main__':
    main()
