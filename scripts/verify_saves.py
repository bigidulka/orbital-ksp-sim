"""V15.1 acceptance, using only private copies of the user's installation."""
import argparse
import re
import shutil
import subprocess
import time
import tomllib
from pathlib import Path
from verify_v15 import ROOT, Session, save, sha


def read(path):
    return tomllib.loads(path.read_text())


def blueprints(q):
    def builtins():
        return {p.name: sha(p) for p in (q.data/'vessels').glob('*.toml')}
    before = builtins()
    assert len(before) == 13
    names = ['Полюс', 'Мир', 'Мир', '月へ 🚀', 'polyus_ix']
    with q:
        q.do('vab_preset polyus_ix')
        rows = [q.send(('vab_save_as ' if i == 2 else 'vab_save ') + title)
                for i, title in enumerate(names)]
        assert q.send('vab_save')['id'] == rows[-1]['id']
        q.shot('library')
    assert len({r['id'] for r in rows}) == len(names)
    entries = q.batch('vab_list', *['vab_load ' + r['id'] for r in rows])
    assert len(entries[0]['blueprints']) == len(rows)
    for loaded, row, name in zip(entries[1:], rows, names):
        assert loaded == row and row['name'] == name and row['parts'] == rows[0]['parts']
    assert before == builtins()
    save(q.path/'catalog.json', dict(before=before, after=builtins(), designs=rows))


def isolated(q):
    def clean(state):
        c = state['career']
        assert c['mode'] == 'Career' and c['funds'] == 50000
        assert c['contracts_done'] == c['science'] == c['flags_count'] == 0
    run = q.batch('quicksave', 'career_mode career', 'state', 'step 1', 'quickload', 'state',
                  scene='orbit', reject=['step 1', 'quickload'])
    clean(run[2])
    clean(run[-1])
    assert run[-1]['flight'] is None
    run = q.batch('step 1', 'run_science', 'quicksave', 'state',
                  scene='orbit', reject=['quicksave'])
    clean(run[-1])
    run = q.batch('career_mode sandbox', 'quickload', 'step 1', 'career_mode career',
                  'load_slot invalid', 'state', reject=['load_slot invalid'])
    clean(run[-1])
    run = q.batch('vab_preset lark_survey', 'launch', 'spawn_station', 'switch_vessel 2',
                  'step 1', 'run_science', 'state')
    assert run[-1]['career']['contracts_done'] == run[-1]['career']['science'] == 0


def profiles(q):
    # Earn real reports and set independent flags. Include a second flag so
    # restoring just the displayed flag count cannot satisfy this test.
    q.batch('vab_preset orbital_starter', 'launch', 'run_science', 'eva', 'sample',
            'plant_flag Север', 'eva_flag Восток', 'board', 'analyze_samples',
            'unlock_tech power', 'save_slot S', 'career_mode career',
            'vab_preset lark_survey', 'launch', 'run_science', 'eva', 'sample',
            'plant_flag Юг', 'board', 'analyze_samples', 'unlock_tech recovery',
            'save_slot C', 'career_mode sandbox', 'save_slot S2',
            'career_mode career', 'quicksave', 'save_slot C2')
    q.batch('quickload', 'save_slot C3', 'career_mode sandbox', 'save_slot S3',
            'career_mode career', 'save_slot C4')
    for key in ['S', 'C']:
        start = q.read(key)
        for suffix in ('2','3','4') if key == 'C' else ('2','3'):
            end = q.read(key+suffix)
            assert start['career'] == end['career'], (key,suffix,'career')
            assert start['checkpoint'] == end['checkpoint']
            assert start['fleet']['active'] == end['fleet']['active']
            assert start['vessel']['name'] == end['vessel']['name']
    s, c = [q.read(k)['career'] for k in ('S','C')]
    assert s['next_flag_id'] == 3 and c['next_flag_id'] == 2
    for field in ('flags', 'completed_reports', 'tech_tree'):
        assert s[field] and c[field] and s[field] != c[field], field
    save(q.path/'profiles.json', {'sandbox': s, 'career': c})


def receipts(q):
    run = q.batch('vab_preset polyus_ix', 'launch', 'save_slot giant',
                  'career_mode career', 'state', 'revert pad', 'load_slot giant',
                  'vab_preset lark_survey', 'launch', 'state', 'save_slot paid',
                  'career_mode sandbox', 'state', 'revert vab', 'state',
                  'career_mode career', 'state', 'revert vab', 'state',
                  reject=['revert pad', 'load_slot giant'])
    assert run[4]['flight'] is None and run[4]['career']['funds'] == 50000
    assert run[12]['flight']['part_count'] == len(q.read('giant')['vessel']['parts'])
    assert run[14]['flight'] is None and run[14]['vab']['vessel_name'] == q.read('giant')['vessel']['name']
    assert run[9]['career'] == run[16]['career'] and run[9]['career']['funds'] < 50000
    assert run[-1]['career']['funds'] == 50000 and run[-1]['flight'] is None
    run = q.batch('load_slot paid', 'revert pad', 'state', 'vab_preset lark_survey',
                  'launch', 'save_slot two', 'revert vab', 'save_slot one',
                  'revert vab', 'state', reject=[8])
    assert run[2]['career'] == run[-1]['career']
    one, two = q.read('one'), q.read('two')
    assert one['career'] == q.read('paid')['career'] and 'checkpoint' not in one
    assert len(two['fleet']['background']) == 1 and not one['fleet']['background']
    assert one['fleet']['active'] == q.read('paid')['fleet']['active']
    run = q.batch('load_slot paid', 'stage', 'throttle 1', 'sas hold', 'step 900',
                  'state', 'quicksave', 'quickload', 'step 2', 'state')
    assert run[5]['career']['contracts_done'] > 0
    assert run[5]['career'] == run[-1]['career']


def flags(q):
    for preset in ('mica_relay', 'lark_survey'):
        run = q.batch('vab_preset ' + preset, 'launch', 'plant_flag A', 'eva_flag B',
                      'state', reject=['plant_flag A','eva_flag B'])
        assert run[-1]['career']['flags_count'] == 0
    q.batch('vab_preset lark_survey', 'launch', 'eva', 'save_slot shore')
    land = q.slot('shore').read_text()
    pos = land.index('\n[vessel]\n')
    water = land[:pos] + land[pos:].replace('splashed = false','splashed = true',1)
    assert land != water
    q.slot('water').write_text(water)
    run = q.batch('load_slot water', 'plant_flag Sea', 'eva_flag Sea', 'state',
                  'load_slot shore', 'plant_flag Land', 'state',
                  reject=['plant_flag Sea','eva_flag Sea'])
    assert run[3]['career']['flags_count'] == 0 and run[-1]['career']['flags_count'] == 1


def bad_slots(q):
    q.batch('vab_preset orbital_starter', 'launch', 'launch', 'launch',
            'save_slot protected', 'save_slot protected')
    path = q.slot('protected')
    backup = path.with_suffix('.bak')
    before = [sha(path), sha(backup)]
    source = path.read_text()
    trace = []
    for prefix in ('','checkpoint.before.','checkpoint.after.'):
        for bg in ('','fleet.background.'):
            section = '[[' + prefix + bg + 'vessel.parts]]'
            at = source.index(section)
            for reason, pattern, value in [
                    ('Cycle','parent_uid = 1','parent_uid = 2'),
                    ('symmetry_count','symmetry_count = 1','symmetry_count = 9'),
                    ('volume',r'ch4 = [0-9.]+','ch4 = 3.78')]:
                changed = source[:at] + re.sub(pattern, value, source[at:], count=1)
                assert changed != source
                q.slot('broken').write_text(changed)
                r = q.batch('load_slot protected','save_slot control','load_slot broken',
                            'save_slot retained', reject=['load_slot broken'])
                assert reason in str(r[2]), (section,reason,r[2])
                assert q.read('control') == q.read('retained')
                assert before == [sha(path), sha(backup)]
                trace.append([section,reason,r[2],before,sha(q.slot('retained'))])
    save(q.path/'faults.json', trace)


    # The shipped flag contract targets Selene. Use its exact predicate in
    # a private home-world fixture to exercise a paid mission without a transfer.
    contracts = q.data/'career/contracts.toml'
    text = contracts.read_text()
    i = text.index('id = "selene_flag"')
    contracts.write_text(text[:i] + text[i:].replace('bodies = ["selene"]', 'bodies = ["terran"]', 1))
    q.batch('career_mode career','vab_preset lark_survey','launch','plant_flag Bad',
            'step 0.1','save_slot cabin','eva','plant_flag Valid','step 0.1',
            'save_slot crew',reject=['plant_flag Bad'])
    def award(slot):
        return next(c['completed'] for c in q.read(slot)['career']['contracts']
                    if c['id']=='selene_flag')
    assert not award('cabin') and award('crew')


def migrations(q, previous):
    samples = dict(v1=ROOT/'crates/sim_core/tests/fixtures/legacy_ecf200d.toml',
                   v2=previous)
    report = {}
    def signature(s):
        fleet = s.get('fleet', {})
        def vehicle(v, ident, runtime):
            return [ident,[p['part_id'] for p in v['parts']],runtime.get('queue',[])]
        return dict(active=fleet.get('active',1), funds=s.get('career',{}).get('funds'),
                    ship=vehicle(s['vessel'],fleet.get('active',1),fleet.get('runtime',{})),
                    others=[vehicle(t['vessel'], t['id'], t['runtime'])
                            for t in fleet.get('background',[])])
    for key, sample in samples.items():
        dest = q.slot(key)
        shutil.copyfile(sample,dest)
        row = q.batch('load_slot '+key,'save_slot recovered')[0]
        assert sha(sample) == sha(dest)
        old,new = signature(read(sample)),signature(q.read('recovered'))
        if key == 'v1':
            assert 'funds' in str(row) and 'queue' in str(row)
            assert old['funds'] is None and new['funds'] == 50000
        assert {**old, 'funds': new['funds']} == new
        if key == 'v2':
            assert old == new and new['others']
        report[key] = [row,sha(dest),old,new]
    q.batch('vab_preset orbital_starter','launch','launch','queue_burn 30 55 0 0',
            'queue_burn 60 14 0 0','save_slot source')
    mod = q.slot('mod')
    mod.write_text(q.slot('source').read_text().replace('pod_mk1','pod_old'))
    original = sha(mod)
    err = q.batch('load_slot mod',reject=['load_slot mod'])[0]
    assert 'pod_old' in str(err) and sha(mod)==original
    parts = (q.data/'parts/pods.toml').read_text().split('[[parts]]')
    (q.data/'parts/mod.toml').write_text('[[parts]]'+parts[1].replace('pod_mk1','pod_new'))
    (q.data/'part_renames.toml').write_text('pod_old = "pod_new"\n')
    row = q.batch('load_slot mod','save_slot remapped')[0]
    assert 'pod_new' in str(row) and sha(mod)==original
    new = signature(q.read('remapped'))
    expected = signature(tomllib.loads(mod.read_text().replace('pod_old','pod_new')))
    assert expected == new and new['ship'][2] and new['others']
    report['mod']=[err,row,original,signature(read(mod)),new]
    save(q.path/'migrations.json',report)


def private_keyboard(q):
    # A nested X server isolates real input from the owner's desktop.
    import os
    import select
    r, w = os.pipe()
    prior = os.environ.get('DISPLAY')
    x = subprocess.Popen(['Xwayland','-displayfd',str(w),'-geometry','1490x945',
                          '-nolisten','tcp','-noreset'],pass_fds=[w])
    os.close(w)
    try:
        assert select.select([r], [], [], 15)[0]
        display = os.read(r, 20).strip().decode()
        assert display.isdigit() and prior != ':'+display
        os.environ['DISPLAY'] = ':'+display
        resume(q)
    finally:
        if prior is not None:
            os.environ['DISPLAY'] = prior
        else:
            os.environ.pop('DISPLAY', None)
        os.close(r)
        x.terminate()
        x.wait(timeout=10)


def keyboard(q, key):
    # Do not activate, type into or send global events to another process.
    win = subprocess.check_output(['xdotool','search','--onlyvisible','--pid',
                                   str(q.child.pid)], text=True).splitlines()
    assert len(win)==1, win
    subprocess.run(['xdotool','windowfocus','--sync',win[0],'key',key],check=True,timeout=4)
    time.sleep(.32)
    q.record('key '+key, q.send('state'))


def resume(q):
    with q:
        q.do('career_mode career','vab_preset lark_survey','launch','pause on',
             'autopilot off 300','step 1')
        time.sleep(.4)
        keyboard(q,'F5')
        primary = q.saves/'quicksave-career.toml'
        first = read(primary)
        active = q.send('state')
        q.do('autopilot off 120')
        keyboard(q,'F9')
        time.sleep(.3)
        q.shot('target')
        q.send('save_slot observed')
        assert q.read('observed')['target_orbit_alt_m']==first['target_orbit_alt_m']==300000
        keyboard(q,'F5')
    with q:
        time.sleep(.55)
        q.shot('continue')
        assert q.send('state')['flight'] is None
        q.send('pause on')
        win = subprocess.check_output(['xdotool','search','--onlyvisible','--pid',
                                       str(q.child.pid)], text=True).strip()
        assert win.isdigit()
        subprocess.run(['xdotool','windowfocus','--sync',win,
                        'mousemove','--window',win,'244','18','sleep','0.25',
                        'mousedown','1','sleep','0.15','mouseup','1'],check=True,timeout=5)
        time.sleep(.36)
        r = q.send('state')
        assert r['flight']==active['flight'] and r['career']==active['career']
        q.shot('restored')
        # WM_DELETE_WINDOW must present the save/discard choice.
        win = subprocess.check_output(['xdotool','search','--onlyvisible','--pid',
                                       str(q.child.pid)], text=True).strip()
        assert win.isdigit()
        from Xlib import display, protocol
        connection = display.Display()
        window = connection.create_resource_object('window', int(win))
        window.send_event(protocol.event.ClientMessage(window=window,
            client_type=connection.intern_atom('WM_PROTOCOLS'),
            data=(32, [connection.intern_atom('WM_DELETE_WINDOW'), 0, 0, 0, 0])))
        connection.sync()
        connection.close()
        time.sleep(.4)
        q.shot('exit')
        q.send('save_slot resumed')
        previous_time = primary.stat().st_mtime_ns
        subprocess.run(['xdotool','mousemove','--window',win,'523','435','sleep','0.25',
                        'mousedown','1','sleep','0.15','mouseup','1'],check=True,timeout=5)
        assert q.child.wait(timeout=6) == 0
        assert primary.stat().st_mtime_ns > previous_time
        q.record('Save and exit', {'ok':True, 'sha256':sha(primary)})
        assert q.read('resumed')['checkpoint']==first['checkpoint']
    backup = primary.with_suffix('.bak')
    assert read(backup) == first
    primary.write_text(primary.read_text().replace('format_version = 2', 'format_version = 9999', 1))
    protected = [sha(primary),sha(backup)]
    run = q.batch('quickload','load_slot missing','continue backup','state',
                  'quicksave','quickload','state',reject=[0,'load_slot missing'])
    assert '9999' in str(run[0])
    assert [sha(primary),sha(backup)] == protected
    for i in [3,-1]:
        assert run[i]['career']==active['career'] and run[i]['flight']==active['flight']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--binary',type=Path,default=ROOT/'target/release/sim_app')
    p.add_argument('--old-fleet',type=Path,required=True)
    args = p.parse_args()
    for test in (isolated, profiles, receipts, flags, bad_slots, migrations, blueprints, private_keyboard):
        s = Session(args.out/test.__name__, args.binary)
        if test is migrations:
            migrations(s,args.old_fleet)
        else:
            test(s)
        print(test.__name__,'OK',flush=True)
