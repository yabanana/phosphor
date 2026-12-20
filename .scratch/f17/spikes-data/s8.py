#!/usr/bin/env python3
"""F17 spike S8 (ticket P09): measure R, the non-F17 part of the CST-1 sum, on main's application.

python3 -I s8.py run OUTDIR     -> 8 runs, one at a time, each under tools/gpu_lock.py
python3 -I s8.py analyse OUTDIR -> R per run, medians, control verdict
"""
import json, os, statistics, subprocess, sys
from pathlib import Path

WT = Path(__file__).resolve().parents[3]  # the worktree root, from .scratch/f17/spikes-data/s8.py
APP = WT / 'build/f16-reference/phosphor'
SCENE = ['--scene', 'procedural', '--bench', '2', '--render-path', 'visibility', '--geometry-path', 'mesh']
SIZE = ['--post', '--resolution', '3840x2160', '--render-scale', '0.6666666']
UNLIT = ['--rt', 'off', '--shadows', 'off', '--lighting', 'legacy', '--gi', 'off', '--reflections', 'off', '--ao', 'off',
         '--lighting-denoise', 'off', '--fog', 'off']
LIT = ['--rt', 'on', '--shadows', 'rt', '--lighting', 'restir', '--gi', 'ddgi', '--gi-grid', '16x8x16', '--gi-rays', '64',
       '--reflections', 'off', '--ao', 'off', '--fog', 'on']
ROWS = {'temporal': SCENE + UNLIT + ['--upscaler', 'temporal'] + SIZE,
        'denoised': SCENE + LIT + ['--lighting-denoise', 'metalfx', '--upscaler', 'native'] + SIZE}
MEASURE = ['--frames', '256', '--warmup', '384', '--fixed-timestep', '--offscreen', '--no-ui', '--no-vsync',
           '--gpu-timing-serial', '--pipeline-sync']
RUNS = [(f'{row}-{i}', ROWS[row]) for row in ('temporal', 'denoised') for i in (1, 2, 3)]
RUNS += [('control-4000', ROWS['temporal'] + ['--debug-gpu-cost', '4000']),
         ('control-8000', ROWS['temporal'] + ['--debug-gpu-cost', '8000'])]
MEMBERS_EXACT = {'Histogram clear', 'Luminance histogram', 'Exposure', 'Temporal reconstruction', 'Display tone map',
                 'Denoised roughness channel'}


def member(name):
    return name.startswith('Post ') or name.startswith('MetalFX ') or name in MEMBERS_EXACT


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SDL_MAC_BACKGROUND_APP='1', SDL_WINDOW_ACTIVATE_WHEN_SHOWN='0')
    for name, argv in RUNS:
        rep = out / f'{name}.json'
        cmd = ['python3', '-I', str(WT / 'tools/gpu_lock.py'), str(APP), *argv, *MEASURE, '--report', str(rep)]
        with open(out / f'{name}.log', 'w') as log:
            log.write(' '.join(cmd) + '\n'); log.flush()
            rc = subprocess.run(cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
        print(name, 'exit', rc, flush=True)


def ms(unit):
    v = unit.get('gpu_ms')
    if isinstance(v, dict):
        return v.get('median', v.get('p50'))
    return v


def analyse(out):
    res = {}
    for name, _ in RUNS:
        p = out / f'{name}.json'
        if not p.exists():
            print(name, 'NO REPORT'); continue
        r = json.loads(p.read_text())
        units = r.get('passes', [])
        total, mixed, names, known = 0.0, [], [], None
        for u in units:
            inner = u.get('passes') or [u['name']]
            flags = [member(n) for n in inner]
            if u['name'] == 'Known cost' or inner == ['Known cost']:
                known = ms(u); continue
            if any(flags) and not all(flags):
                mixed.append(u['name'])
            if all(flags):
                total += ms(u); names.append((u['name'], round(ms(u), 4)))
        res[name] = dict(R=total, known=known, mixed=mixed, alloc=r.get('gpu_allocations'), units=names,
                         size={k: r.get(k) for k in r if 'width' in k or 'height' in k or 'resolution' in k or 'render' in k})
        print(name, 'R=%.4f' % total, 'known=', known, 'alloc=', r.get('gpu_allocations'), 'mixed=', mixed)
        print('   ', names)
    for row in ('temporal', 'denoised'):
        vals = [res[f'{row}-{i}']['R'] for i in (1, 2, 3) if f'{row}-{i}' in res]
        if vals:
            print(row, 'median %.4f' % statistics.median(vals), 'spread %.4f' % (max(vals) - min(vals)), vals)
    a, b = res.get('control-4000'), res.get('control-8000')
    if a and b and a['known'] and b['known']:
        ratio = b['known'] / a['known']
        move = ((b['R'] + b['known']) - (a['R'] + a['known'])) / (b['known'] - a['known'])
        print('control ratio %.3f (1.5..2.5)  move %.3f (0.5..1.5)' % (ratio, move),
              'TRUSTED' if 1.5 <= ratio <= 2.5 and 0.5 <= move <= 1.5 else 'NOT TRUSTED')
    (out / 'analysis.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'analyse': analyse}[sys.argv[1]](Path(sys.argv[2]))
