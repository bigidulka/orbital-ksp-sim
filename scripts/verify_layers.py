"""B07 / Q7. Paired, paused frames from a private Orbital GUI session.

python3 scripts/verify_layers.py OUT --binary /abs/path/sim_app
Requires Pillow and NumPy. No video encoder, browser or network required.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from verify_v15 import Session, save, private_display


ROOT = Path(__file__).resolve().parents[1]
CAM = "cam 2.31 -0.34 48 -42"
MET = 7.1904
FPS = 20
THRESHOLD = 10
LAYERS = ("both", "hot", "steam", "off")
PASSES = (("bloom", "0.70"), ("clean", "0"))
LIMIT = 50_000_000


class InvalidFrame(ValueError):
    pass


def check_frame(pixels):
    if (pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 32 or
            np.ptp(pixels).item() < 12 or max(np.std(pixels[::8, ::8], axis=(0, 1))) < 3):
        raise InvalidFrame("empty_or_flat_frame")


def diff(first, second):
    # Validate both images BEFORE subtraction. Black minus a good frame
    # would otherwise pass a test that merely counts changed pixels.
    check_frame(first)
    check_frame(second)
    if first.shape != second.shape:
        raise InvalidFrame("different_size")
    return first.astype(np.int16) - second.astype(np.int16)


def percent(x):
    return round(100. * float(np.mean(x)), 5)


def hist(a):
    return np.bincount(a.astype(np.uint8) // 16, minlength=16).tolist()


def measure(values):
    """16 digital levels/bin. Input is Nx3, already on a fixed support."""
    rgb = values.astype(np.float32)
    hi = np.max(rgb, axis=1)
    lo = np.min(rgb, axis=1)
    chroma = hi-lo
    return dict(n=len(rgb), mean_rgb=np.mean(rgb, axis=0, dtype=np.float64).round(3).tolist(),
                rgb_hist=[hist(c) for c in rgb.T], chroma_hist=hist(chroma),
                saturation_pct=percent(chroma / np.maximum(hi, 1.)),
                white_pct=percent((lo >= 235) & (chroma <= 20)),
                clipped_pct=percent(lo >= 252))


def color_regression(reference, candidate):
    """Detect blowing out a colored part of the jet, independent of mask area."""
    lost = reference["saturation_pct"] - candidate["saturation_pct"]
    white = candidate["white_pct"] - reference["white_pct"]
    clipped = candidate["clipped_pct"] - reference["clipped_pct"]
    return dict(color_loss=bool(lost > 0.5 and max(white, clipped) > 10.),
                saturation_loss_pp=round(lost, 5), white_change_pp=round(white, 5),
                clipped_change_pp=round(clipped, 5))


def masks(frames):
    hot = diff(frames["hot"], frames["off"])
    steam = diff(frames["steam"], frames["off"])
    combined = diff(frames["both"], frames["off"])
    # Both single-layer captures retain exactly the same scene. Do not
    # estimate light by subtracting steam from the composited image, as that
    # layer attenuates the plume. Soft particles can darken OR lighten pixels.
    jet = np.max(hot, axis=2) >= THRESHOLD
    vapor = np.max(np.abs(steam), axis=2) >= THRESHOLD
    for name, area in [("hot", jet), ("steam", vapor)]:
        if np.count_nonzero(area) < 100 or np.mean(area) > .95:
            raise InvalidFrame(f"{name}_missing_or_unrelated_frames")
    if np.count_nonzero(np.max(np.abs(combined), axis=2) >= THRESHOLD) < 100:
        raise InvalidFrame("missing_combined_effects")
    if np.array_equal(jet, vapor) or np.array_equal(frames["both"], frames["hot"]):
        raise InvalidFrame("layers_not_independent")
    return dict(hot=jet, steam=vapor, overlap=jet & vapor)


def analyze(frames, output):
    regions = {name: masks(pair) for name, pair in frames.items()}
    # A single common mask avoids measuring bloom itself as a larger jet.
    footprint = regions["clean"]["hot"]
    vapor = regions["clean"]["steam"]
    masks_out = {}
    for kind, region in regions["clean"].items():
        name = f"mask-{kind}.png"
        Image.fromarray(region.astype(np.uint8)*255).save(output/name)
        masks_out[kind] = name
    report = {}
    for name, group in frames.items():
        hot, steam, off = group["hot"], group["steam"], group["off"]
        signal = np.clip(diff(hot, off), 0, 255)
        mist = np.abs(diff(steam, off))
        report[name] = dict(
            mask_pixels={kind:int(m.sum()) for kind,m in regions[name].items()},
            hot_signal=measure(signal[footprint]), steam_delta=measure(mist[vapor]),
            hot_on_screen=measure(hot[footprint]), off_same_region=measure(off[footprint]),
            both_same_region=measure(group["both"][footprint]),
        )
        if hot.shape[:2] == (840,1360):
            report[name]["q7_both_center"] = measure(group["both"][340:360,670:690].reshape(-1,3))
    # Controls exercise the same functions as the actual measurements.
    good = frames["clean"]
    try:
        masks(dict(good, hot=np.zeros_like(good["hot"])))
    except InvalidFrame as exc:
        empty = str(exc)
    else:
        raise AssertionError("An empty first frame was accepted")
    assert empty == "empty_or_flat_frame"
    original = report["clean"]["hot_on_screen"]
    boosted = np.minimum(8 * good["hot"][footprint].astype(np.uint16),255)
    overexposed = measure(boosted)
    control = color_regression(original, overexposed)
    assert control["color_loss"], ("Missed synthetic overexposure", control)
    assert not color_regression(original, original)["color_loss"]
    return dict(
        mask_files=masks_out, mask_threshold=THRESHOLD,
        method="Display RGB after tone mapping. Main signal = max(hot - off, 0), never both - steam. "
               "Both settings sampled on the same no-bloom mask. This is not a linear HDR measurement.",
        histogram_bin_edges=list(range(0,257,16)), exposures=report,
        bloom_change=color_regression(original, report["bloom"]["hot_on_screen"]),
        negative_controls=dict(blank_first_rejected=empty,
                               gain_8x=dict(**control, measurement=overexposed)),
    )


def image_uri(image, lossless=False):
    data = BytesIO()
    if lossless:
        image.save(data, format="PNG")
        mime = "image/png"
    else:
        image.save(data, format="JPEG", quality=91, subsampling=0)
        mime = "image/jpeg"
    return "data:"+mime+";base64,"+base64.b64encode(data.getvalue()).decode("ascii")


def html(path, report, series, captures):
    # Only previews are JPEG. Metrics and object masks use the native PNGs.
    layers = {k:{name:image_uri(Image.fromarray(arr)) for name,arr in group.items()}
              for k,group in captures.items()}
    views = {}
    for key, name in report["mask_files"].items():
        with Image.open(path/name) as mask:
            views[key] = image_uri(mask, lossless=True)
    data = dict(frames=series, layers=layers, masks=views, report=report)
    (path/"index.html").write_text(PAGE.replace("__BUNDLE__", json.dumps(data, ensure_ascii=False,
                                                                       allow_nan=False)), encoding="utf-8")


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Полюс IX · Контроль выхлопа</title>
<style>
*{box-sizing:border-box}body{background:#071019;color:#e4ecf7;font:16px/1.5 system-ui;margin:auto;max-width:1180px;padding:3vw}
h1,h2{font-weight:550;letter-spacing:-.03em;margin:.4em 0}small,p{color:#b4c7da}p{max-width:78ch}
a,output,b{color:#80deff}section{margin:2em 0}img{width:100%;display:block;background:#101b28;border-radius:8px}
nav,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:.6em 0}
button,select{cursor:pointer;background:#142b40;color:#eff8ff;padding:.6em .9em;border-radius:6px;border:1px solid #30516e;font:inherit}
button:hover,button:focus,select:focus{border-color:#7be0ff}input{flex:1;accent-color:#74d7fd;min-width:135px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
figure{margin:0}figcaption{margin-bottom:5px}.hist{display:flex;align-items:end;gap:3px;height:135px;border-bottom:1px solid #7192aa;margin-top:12px}
.hist span{flex:1;display:flex;align-items:end;gap:2px;height:100%}.hist i{flex:1;min-height:0}
#track{font-variant-numeric:tabular-nums}strong{color:#ffcb78}
@media(max-width:620px){.pair{grid-template-columns:1fr}h1{font-size:1.55em}}
</style>
<main><small>ORBITAL · Q7 / B07</small><h1>Полюс IX · Свет и пар</h1>
<p>Камера закреплена на аппарате. Шаги измерены по времени симуляции. При просмотре на скорости 1× кадры идут в том же темпе, даже если на их захват потребовалось больше времени.</p>
<section><img id="film" alt="Кадр полёта"><nav>
<button id="play">Пуск 1×</button><button id="prev" aria-label="Предыдущий кадр">←</button><button id="next" aria-label="Следующий кадр">→</button>
<input type="range" id="seek" min="0" value="0" step="1" aria-label="Номер кадра"><output id="track"></output></nav>
<small>Пробел запускает или останавливает воспроизведение. Стрелки переключают кадры.</small></section>
<section><h2>Одна сцена при MET 7,1904 с</h2><nav><select id="layer" aria-label="Слой">
<option value="both">Все эффекты</option><option value="hot">Только факел</option>
<option value="steam">Только частицы</option><option value="off">Фон</option></select>
<select id="mask" aria-label="Маска"><option value="">Показать пару</option><option value="hot">Маска факела</option>
<option value="steam">Маска частиц</option><option value="overlap">Перекрытие</option></select></nav>
<div class="pair"><figure><figcaption>Свечение 0,70</figcaption><img id="a" alt="Со свечением"></figure>
<figure><figcaption id="caption">Свечение выключено</figcaption><img id="b" alt="Сравнение"></figure></div></section>
<section><h2>Цвет факела без пара и фона</h2><p>Из кадра с одним факелом вычтен фон. Область замера одинакова для двух настроек. Сравнение идёт по экранным значениям RGB после тональной обработки.</p>
<select id="channel" aria-label="Показатель"><option value="3">Разница между максимумом и минимумом RGB</option>
<option value="0">Красный канал</option><option value="1">Зелёный канал</option><option value="2">Синий канал</option></select>
<div id="hist" class="hist"></div><div class="row"><small>0</small><span style="flex:1"></span><small>255</small></div>
<b>Без свечения</b> · <strong>Со свечением</strong><p id="stat"></p>
<p id="tests"></p><small>График показывает число пикселей в каждом из 16 интервалов. Облегчённые копии кадров встроены в страницу. Для расчётов использованы исходные PNG.</small></section></main>
<script>
const data=__BUNDLE__, r=data.report, $=id=>document.getElementById(id), count=data.frames.length;
const frames=data.frames.map(uri=>{const img=new Image();img.src=uri;return img;});
let i=0, playing=false, start=0, token=0;
$('seek').max=count-1;
function show(k){i=(k+count)%count;$('film').src=frames[i].src;$('seek').value=i;
 $('track').textContent=(i+1)+' / '+count+' · MET '+r.sequence[i].met_s.toFixed(4)+' с';}
function stop(){playing=false;token++;$('play').textContent='Пуск 1×';}
function play(){if(playing){stop();return;}
 playing=true;$('play').textContent='Пауза';start=performance.now()-i*1000/r.fps;const mark=++token;
 function tick(now){if(mark!==token)return;const k=Math.max(0,Math.floor((now-start)*r.fps/1000))%count;
 if(k!==i)show(k);requestAnimationFrame(tick);}requestAnimationFrame(tick);}
function step(d){stop();show(i+d);}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('play').onclick=play;
$('seek').oninput=e=>{stop();show(Number(e.target.value));};
document.addEventListener('keydown',e=>{if(['SELECT','INPUT','BUTTON'].includes(e.target.tagName))return;
 if(['ArrowRight','ArrowLeft',' '].includes(e.key)){e.preventDefault();if(e.key===' ')play();else step(e.key==='ArrowRight'?1:-1);}});
function pair(){const mode=$('layer').value, m=$('mask').value;
 $('a').src=data.layers.bloom[mode];$('b').src=m?data.masks[m]:data.layers.clean[mode];
 $('caption').textContent=m?$('mask').selectedOptions[0].textContent:'Свечение выключено';}
function chart(){const k=Number($('channel').value);
 const hist=['clean','bloom'].map(s=>{const z=r.exposures[s].hot_signal;return k===3?z.chroma_hist:z.rgb_hist[k];});
 const peak=Math.max(1,...hist.flat());$('hist').replaceChildren();
 for(let j=0;j<16;j++){const bar=document.createElement('span');
 bar.title=(16*j)+'–'+(16*j+15)+' · '+hist[0][j]+' / '+hist[1][j];
 hist.forEach((v,c)=>{const a=document.createElement('i');a.style.height=100*v[j]/peak+'%';
 a.style.background=c?'#ffcb78':'#80deff';bar.append(a);});$('hist').append(bar);}}
$('channel').onchange=chart;$('layer').onchange=pair;$('mask').onchange=pair;pair();chart();show(0);
const e=r.exposures;
$('stat').textContent='Пикселей в маске факела '+e.clean.hot_signal.n+'. Средняя насыщенность разности составляет '+
 e.clean.hot_signal.saturation_pct.toFixed(2)+'% без свечения и '+e.bloom.hot_signal.saturation_pct.toFixed(2)+'% со свечением.';
const nc=r.negative_controls;
$('tests').textContent=nc.blank_first_rejected&&nc.gain_8x.color_loss?
 'Проверка отклонила пустой первый кадр и обнаружила потерю цвета при восьмикратном усилении яркости.':'Не прошли проверки контроля.';
</script></html>"""


def frozen_state(q, expected):
    s = q.send("state")
    w = s["flight"]
    assert s["paused"] and not s["pause_menu_open"] and not s["settings_open"]
    assert abs(w["met_s"]-expected) < .00011, (expected, w["met_s"])
    assert w["thrust_n"] > 0 and not w["destroyed"] and not w["landed"], w
    return w


def acquire(q, name):
    file = q.shot(name)
    with Image.open(file) as im:
        if im.size != (1360,840):
            raise InvalidFrame(f"Q7 requires 1360x840, got {im.size}")
        pixels = np.asarray(im.convert("RGB"))
    check_frame(pixels)
    return pixels, dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def run(q):
    q.batch("vab_preset polyus_ix", "launch", "throttle 1", "stage", "sas hold", "save_slot tower")
    captures = {}
    paths = {}
    with private_display(), q:
        q.do("pause on", "load_slot tower", "pause on", "hud cinematic", "quality native",
             "graphics 4 on on 0.70", "layers both", CAM)
        start = q.send("state")["flight"]["met_s"]
        # The particle solver rejects single jumps >0.5 s. Feed an actual
        # succession of frames and finish at the exact Q7 simulation epoch.
        assert 0. <= start < .18
        for _ in range(35):
            q.send("step 0.2")
        q.send(f"step {MET-7.-start:.9f}")
        fixed = frozen_state(q, MET)
        time.sleep(4.8)
        for setting,bloom in PASSES:
            q.send("graphics 4 on on "+bloom)
            captures[setting], paths[setting] = {}, {}
            for layer in LAYERS:
                q.send("layers "+layer)
                assert frozen_state(q,MET) == fixed
                pic, info = acquire(q, f"{setting}-{layer}")
                captures[setting][layer] = pic
                paths[setting][layer] = info
        assert frozen_state(q,MET) == fixed
        report = analyze(captures, q.path)
        report.update(met_s=MET, camera=CAM, width=1360, height=840, vessel="polyus_ix",
                      flight=fixed, pairs=paths, fps=FPS)
        q.do("graphics 4 on on 0.70","layers both")
        sequence = [dict(met_s=MET, **paths["bloom"]["both"])]
        base = captures["bloom"]["both"]
        frames = [image_uri(Image.fromarray(base))]
        for i in range(1,FPS):
            # Leave room for the single-file player and avoid growing large captures.
            if sum(p.stat().st_size for p in q.path.rglob("*") if p.is_file()) > 39_000_000:
                break
            q.send(f"step {1./FPS:.9f}")
            f = frozen_state(q, MET+i/FPS)
            picture, info = acquire(q, f"frame-{i:02}")
            assert not np.array_equal(picture, base), ("Repeated frame", i)
            frames.append(image_uri(Image.fromarray(picture)))
            sequence.append(dict(met_s=f["met_s"], **info))
            base = picture
        assert len(frames) >= 8, "Insufficient live frames"
        report.update(sequence=sequence, duration_s=len(frames)/FPS, ok=True)
        save(q.path/"layers.json",report)
    html(q.path,report,frames,captures)
    size = sum(p.stat().st_size for p in q.path.rglob("*") if p.is_file())
    assert size < LIMIT, size
    print(f"B07 passed · {len(frames)} frames at {FPS} fps · {size/1e6:.1f} MB",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--binary",type=Path,default=ROOT/"target/release/sim_app")
    opts = parser.parse_args()
    run(Session(opts.out,opts.binary))


if __name__ == "__main__":
    main()
