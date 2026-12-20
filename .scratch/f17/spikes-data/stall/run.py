import json, os, subprocess, sys
from pathlib import Path
WT = Path(__file__).resolve().parents[4]
APP = WT / 'build/f16-reference/phosphor'
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SCENE = ['--scene', 'procedural', '--bench', '2', '--render-path', 'visibility', '--geometry-path', 'mesh']
UNLIT = ['--rt', 'off', '--shadows', 'off', '--lighting', 'legacy', '--gi', 'off', '--reflections', 'off', '--ao', 'off',
         '--lighting-denoise', 'off', '--fog', 'off', '--upscaler', 'temporal', '--post']
BASE = ['--frames', '128', '--warmup', '256', '--fixed-timestep', '--offscreen', '--no-ui', '--no-vsync', '--pipeline-sync']
RUNS = {
 'A-4k-s0.667-serial': ['--resolution', '3840x2160', '--render-scale', '0.6666666', '--gpu-timing-serial'],
 'B-4k-s0.667-noserial': ['--resolution', '3840x2160', '--render-scale', '0.6666666'],
 'C-4k-s0.5-serial': ['--resolution', '3840x2160', '--render-scale', '0.5', '--gpu-timing-serial'],
 'D-1080-s0.667-serial': ['--resolution', '1920x1080', '--render-scale', '0.6666666', '--gpu-timing-serial'],
}
env = dict(os.environ, SDL_MAC_BACKGROUND_APP='1', SDL_WINDOW_ACTIVATE_WHEN_SHOWN='0')
for name, extra in RUNS.items():
    rep = OUT / f'{name}.json'
    cmd = ['python3', '-I', str(WT / 'tools/gpu_lock.py'), str(APP), *SCENE, *UNLIT, *extra, *BASE, '--report', str(rep)]
    with open(OUT / f'{name}.log', 'w') as log:
        rc = subprocess.run(cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
    print(name, 'rc', rc, flush=True)
    if not rep.exists(): continue
    r = json.loads(rep.read_text())
    def ms(u):
        v = u.get('gpu_ms'); return v.get('median', v.get('p50')) if isinstance(v, dict) else v
    units = {u['name']: ms(u) for u in r.get('passes', [])}
    tot = sum(v for v in units.values() if v)
    print('   TR=%.4f  sum_units=%.4f  alloc=%s' % (units.get('Temporal reconstruction', -1), tot, r.get('gpu_allocations')),
          {k: r[k] for k in r if 'gpu' in k.lower() and not isinstance(r[k], (list, dict))}, flush=True)
