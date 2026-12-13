"""B05/B06. Real GL readback and controlled cap / overload / recovery."""
import argparse
import math
from pathlib import Path
import subprocess
import time
from PIL import Image
from verify_v15 import ROOT, Session, save, private_display
from verify_frame_clock import verified_report


def read(q):
    state = q.send('state')
    d = state['display']
    actual = d['actual']
    assert d['reason'] and .85 <= d['scale'] <= 1
    assert actual and actual['hdr']
    # The pass record is for a finished frame. If a level just switched,
    # take the following frame before comparing the two readings.
    if actual['scale'] != d['scale']:
        d = q.send('state')['display']
        actual = d['actual']
    assert actual['scale'] == d['scale']
    for native, scene in zip(actual['viewport'], actual['scene']):
        assert math.ceil(native*d['scale']) <= scene <= math.ceil(native*d['scale'])+1
        assert scene >= native*.85
    return d


def resize(q, w, h):
    # This window belongs to a private Xwayland instance.
    win = subprocess.check_output(['xdotool','search','--onlyvisible','--pid',
                                   str(q.child.pid)], text=True).strip()
    assert win.isdigit()
    subprocess.run(['xdotool','windowsize','--sync',win,str(w),str(h)],check=True,timeout=6)
    time.sleep(.5)


def verify(q):
    q.batch('vab_preset polyus_ix','launch','save_slot heavy')
    points = {}
    with q:
        q.do('pause on','sound on 0.26','graphics 4 on on 0.70')
        for cap in (60,120,0):
            for heavy in (False,True):
                if heavy:
                    q.do('load_slot heavy','pause on','cam 0.35 0.05 159 0')
                else:
                    q.do('scene hangar','vab_new pod_mk1')
                q.do('quality auto',f'pacing 120 {cap}')
                time.sleep(.75)
                q.send('benchmark start')
                time.sleep(1.75)
                result = verified_report(q)
                display = read(q)
                assert display['target_fps']==120 and display['cap']==cap
                if cap:
                    assert 0 < result['fps'] <= cap*1.04
                if not heavy:
                    assert display['level']==0, display
                    assert result['metrics']['quality_level']['p99']==0
                label = ('heavy' if heavy else 'light') + '-' + str(cap)
                points[label]=dict(result=result,display=display)
                save(q.path/'pacing.json',points)
                print(label,result['fps'],display['level'],flush=True)
        q.do('quality native','hud full')
        resize(q,2720,1680)
        q.shot('native')
        base=read(q)
        assert base['level']==0 and base['actual']['msaa']==4 and base['actual']['ssao']
        assert base['actual']['shadows'] and base['actual']['bloom']==.7
        # A controlled overload tests the bound independently of GPU model.
        q.do('quality auto','pacing 360 0')
        timed=[]
        t0=time.monotonic()
        while time.monotonic()-t0 < 16:
            time.sleep(.25)
            d=read(q)
            timed.append([time.monotonic()-t0,d])
            if d['level']==7 and d['actual']['scale']==.85:
                break
        save(q.path/'load.json',timed)
        assert d['level']==7 and d['scale']==.85, d
        a=d['actual']
        assert a['msaa']==1 and not a['ssao'] and not a['shadows'] and a['bloom']==0
        scaled=q.shot('scaled')
        assert Image.open(scaled).size==Image.open(q.path/'native.png').size==(2720,1680)
        assert a['viewport']==base['actual']['scene']
        q.send('settings on')
        time.sleep(.25)
        q.shot('effective')
        q.do('settings off','scene hangar','vab_new pod_mk1','pacing 120 60')
        resize(q,1360,840)
        t1=time.monotonic()
        returned=[]
        while time.monotonic()-t1 < 42:
            time.sleep(.35)
            d=read(q)
            returned.append([time.monotonic()-t1,d])
            if d['level']==0:
                break
        save(q.path/'recovery.json',returned)
        assert returned[0][1]['level'] >= 6
        assert d['level']==0 and d['scale']==1 and returned[-1][0]>15, d
        q.do('pacing 60 120','quality balanced','graphics 2 off on 0.70',
             'sound on 0.26','settings on')
        time.sleep(.4)
        q.shot('before-restart')
        prior = read(q)
        assert prior['request']=='balanced' and prior['level']==2
        assert abs(prior['actual']['bloom']-.42)<.001 and prior['actual']['msaa']==2
    with q:
        time.sleep(.85)
        d=read(q)
        for k in ('request','level','target_fps','cap','scale','audio_volume','muted'):
            assert prior[k]==d[k], (k,prior,d)
        assert d['audio_volume']==.26 and d['muted'] and d['target_fps']==60 and d['cap']==120
        for k in ('msaa','ssao','shadows','bloom','scale'):
            assert prior['actual'][k]==d['actual'][k], (k,prior,d)
        q.send('settings on')
        time.sleep(.3)
        q.shot('after-restart')
        save(q.path/'restart.json',dict(before=prior,after=d))
        print('Overload, native HUD, gradual recovery and restart OK')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--binary',type=Path,default=ROOT/'target/release/sim_app')
    opts=p.parse_args()
    with private_display('2800x1780'):
        verify(Session(opts.out,opts.binary))
