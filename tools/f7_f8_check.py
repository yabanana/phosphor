#!/usr/bin/env python3
"""Sequential F7/F8 GPU acceptance. Run with the quality venv (mise Python).

Functional readbacks and negative controls are separate from temporal clips.
Every renderer invocation preserves raw exit status and a binary/asset manifest.
It holds the lock of tools/gpu_lock.py. --quality takes longer and writes
480 deterministic frames per clip; these are quality data, never timings.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import gpu_lock
from run_checked import run_checked


class SkipPane(Exception):
    """--no-pane: raised before ticket 20b's pane entry."""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,default=Path('build'))
    parser.add_argument('--out',type=Path,default=Path('build/f7-f8-check'))
    parser.add_argument('--quality',action='store_true')
    parser.add_argument('--quality-only',action='store_true')
    parser.add_argument('--context-quality',action='store_true',help='exposure and per-view DRS clips')
    # F16 battery attempt 5 (20a.c4 / c5): history-1 fails on the F15 base build too, and its RuntimeError stopped every later case,
    # so the final-vs-base state comparison (20a.c6) covered nothing past it.  --keep-going records a failed run and goes on (exit 1
    # at the end as before); --no-pane leaves out ticket 20b's pane entry, which a binary without the pane-room scenario (the F15
    # base) cannot run and which gate 20B1-F7F8 measures on its own.  Both are additive (gate 20B1-F7F8-ADDITIVE).
    parser.add_argument('--keep-going',action='store_true',help='record a failed run and go on; summary.json lists every case')
    parser.add_argument('--no-pane',action='store_true',help="leave out ticket 20b's pane entry (not with --context-quality)")
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.no_pane and args.context_quality:parser.error('--no-pane stops before the --context-quality cases')
    with gpu_lock.hold(blocking=False):check(args)


def check(args):
    app=str(args.build/'phosphor')
    common=['--offscreen','--no-ui','--no-vsync','--fixed-timestep','--warmup','0']
    results=[]
    def run(name, flags, expected=0, required=(), validation=True):
        env=os.environ.copy()
        for key in ('MTL_DEBUG_LAYER','MTL_SHADER_VALIDATION','MTL_DEBUG_LAYER_WARNING_MODE'):env.pop(key,None)
        if validation:env.update(MTL_DEBUG_LAYER='1',MTL_SHADER_VALIDATION='1',MTL_DEBUG_LAYER_WARNING_MODE='nslog')
        # F16 closure decision D1: a shader-validated run passes --no-pipeline-archive (archive lookups are rejected under shader
        # validation) and --pipeline-sync (its captures, compared exactly below, come from final pipelines, never from a validated
        # compile still running); the unvalidated runs (clips, held-out views) are unchanged.
        sv=['--no-pipeline-archive','--pipeline-sync'] if validation else []
        gpu_lock.require_idle(name)
        result=run_checked([app,*common,*flags,*sv],args.out/(name+'.log'),expected=expected,required=required,env=env,timeout=120)
        results.append({'name':name,'passed':result['passed'],'status':name+'.log.status.json'})
        print(('PASS' if result['passed'] else 'FAIL')+': '+name,flush=True)
        if not result['passed']:raise RuntimeError(str(result['failures']))
    if args.keep_going:
        strict_run=run
        def run(name, flags, expected=0, required=(), validation=True):
            try:strict_run(name,flags,expected,required,validation)
            except gpu_lock.GpuBusy:raise
            except RuntimeError:pass  # its result is already in results (passed false) and FAIL is printed
    # F16 closure (F78): the bench-1 temporal cases whose scene has constant base-model materials must check at least one analytic
    # guide sample, like history-1/2/3 (a case whose samples are all skipped would otherwise pass without comparing the guides).
    # adaptive (the analytic comparison is off under adaptive shading) and alpha (every Sponza material is textured) have none by
    # design.  Additive (gate 20B1-F7F8-ADDITIVE): a wrapper, the case lines stay as they are.
    ANALYTIC_GUIDE_CASES=('apple9','tile-guides','exposure')
    unchecked_run=run
    def run(name, flags, expected=0, required=(), validation=True):
        if name in ANALYTIC_GUIDE_CASES:required=(*required,'analytic guides [1-9]')
        unchecked_run(name,flags,expected,required,validation)
    def compare(name,left,right,tolerance=0):
        result=subprocess.run([str(args.build/'image_diff'),str(left),str(right),'--tolerance',str(tolerance)],text=True,capture_output=True)
        (args.out/(name+'.txt')).write_text(result.stdout+result.stderr)
        results.append({'name':name,'passed':result.returncode==0,'result':result.stdout.strip()})
        print(result.stdout.strip(),flush=True)
    def compare_textured(name,left,right):
        # Calibrated on the initial Sponza shot, then tested on a held-out
        # camera/resolution. Analytic UV gradients and raster derivatives do
        # not select bit-identical anisotropic samples; exact comparisons
        # still apply to binning and tile variants of the same resolve.
        import numpy as np
        from PIL import Image
        a=np.asarray(Image.open(left).convert('RGB'),dtype=np.float64)
        b=np.asarray(Image.open(right).convert('RGB'),dtype=np.float64)
        delta=np.max(abs(a-b),axis=2);mse=np.mean(((a-b)/255)**2)
        psnr=100.0 if mse==0 else float(-10*np.log10(mse))
        # The indexed and mesh forward baselines also disagree at isolated
        # alpha-cutout edges (up to 120/255 on the held-out view). A raw max
        # is discontinuous at cutoff; require outliers to stay inside the
        # one-pixel reference footprint instead of relaxing global quality.
        padded=np.pad(a,((1,1),(1,1),(0,0)),mode='edge');lo=a.copy();hi=a.copy()
        for y in range(3):
            for x in range(3):
                sample=padded[y:y+a.shape[0],x:x+a.shape[1]]
                lo=np.minimum(lo,sample);hi=np.maximum(hi,sample)
        outside=np.maximum(lo-b,0)+np.maximum(b-hi,0)
        result={'name':name,'psnr_db':psnr,'p99_delta':float(np.percentile(delta,99)),
                'max_delta':float(delta.max()),'max_outside_support':float(outside.max()),
                'fraction_delta_over_16':float(np.mean(delta>16)),
                'limits':{'psnr_min_db':50,'p99_delta_max':4,'fraction_delta_over_16_max':0.0005}}
        result['passed']=psnr>=50 and result['p99_delta']<=4 and result['fraction_delta_over_16']<=0.0005
        results.append(result);(args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    try:
        if not args.quality_only and not args.context_quality:
            # Baseline references use the exact same scene, frame and camera.
            for bench,scene in ((1,'procedural'),(4,'assets/sponza/Sponza.gltf')):
                images={}
                for path,flags in (
                    ('forward',['--render-path','forward']),
                    ('generic',['--render-path','visibility','--material-binning','off']),
                    ('binned',['--render-path','visibility','--material-binning','on']),
                    ('tile',['--tile-resolve','--meshlet-cull','frustum'])):
                    name=f'b{bench}-{path}';images[path]=args.out/(name+'.png')
                    run(name,['--bench',str(bench),'--scene',scene,'--frames','31','--resolution','640x360',
                        *flags,'--capture',str(images[path]),'--report',str(args.out/(name+'.json'))])
                if bench==4:compare_textured('b4-forward-resolve',images['forward'],images['generic'])
                else:compare(f'b{bench}-forward-resolve',images['forward'],images['generic'],1)
                compare(f'b{bench}-bins',images['generic'],images['binned'])
                compare(f'b{bench}-tile',images['generic'],images['tile'])
            # Different camera, resolution and later frame from calibration.
            for technique in ('forward','visibility'):
                run('heldout-'+technique,['--bench','4','--scene','assets/sponza/Sponza.gltf','--frames','260',
                    '--resolution','1280x720','--temporal-script','--render-path',technique,
                    '--capture',str(args.out/('heldout-'+technique+'.png'))],validation=False)
            compare_textured('heldout-forward-resolve',args.out/'heldout-forward.png',args.out/'heldout-visibility.png')
            for flight in (1,2,3):
                run(f'history-{flight}',['--bench','2','--frames','40','--resolution','641x361','--post',
                    '--upscaler','temporal','--auto-exposure','--debug-visibility','--resolution-script','9',
                    '--temporal-views','2','--frames-in-flight',str(flight)],required=('analytic guides [1-9]','histogram exact'))
            for name,flags in (
                ('apple9',['--force-family','apple9','--render-scale','.5']),
                ('adaptive',['--adaptive-shading']),('tile-guides',['--tile-resolve','--meshlet-cull','frustum']),
                ('alpha',['--bench','4','--scene','assets/sponza/Sponza.gltf']),
                ('exposure',['--auto-exposure','--exposure-script'])):
                run(name,['--bench','1','--frames','32','--resolution','640x360','--post','--upscaler','temporal',
                          '--debug-visibility',*flags])
            for kind in ('motion','guide','exposure'):
                run('negative-'+kind,['--bench','2','--frames','3','--resolution','320x180','--post','--debug-visibility',
                        '--debug-'+kind+'-corrupt'],expected=1,required=(r'\| FAIL',))
            run('negative-feedback',['--bench','1','--frames','8','--resolution','320x180','--debug-feedback-error','3'],
                expected=1,required=('feedback',),validation=False)
            run('feedback-drain',['--bench','1','--frames','12','--resolution','320x180','--debug-feedback-delay-ms','50'])
            run('negative-history-age',['--bench','1','--frames','4','--resolution','320x180','--post','--debug-visibility',
                '--debug-history-corrupt'],expected=1,required=('pose history [1-9]',))
            run('post-curves',['--bench','1','--frames','1','--resolution','320x180','--debug-post-curves'],
                required=('POST-CURVES.*PASS',))
            run('negative-post-curves',['--bench','1','--frames','1','--resolution','320x180','--debug-post-curves',
                '--debug-post-curves-corrupt'],expected=1,required=('POST-CURVES.*FAIL',))
        if args.quality or args.quality_only:
            from temporal_check import measure,contact_sheet
            thresholds=json.loads(Path('tools/testdata/temporal_thresholds.json').read_text())
            for bench,scene in ((1,'procedural'),(4,'assets/sponza/Sponza.gltf')):
                clips={}
                for variant,flags in (
                    ('reference',['--upscaler','native','--reference-scale','4']),
                    ('control',['--upscaler','temporal','--render-scale','.75','--debug-upscaler-reset']),
                    ('temporal',['--upscaler','temporal','--render-scale','.75']),
                    ('adaptive',['--upscaler','temporal','--render-scale','.75','--adaptive-shading']),
                    ('tile',['--upscaler','temporal','--render-scale','.75','--tile-resolve','--meshlet-cull','frustum'])):
                    name=f'clip-b{bench}-{variant}';clips[variant]=args.out/name
                    run(name,['--bench',str(bench),'--scene',scene,'--frames','480','--resolution','320x180','--post',
                        '--temporal-script','--no-gpu-timing',*flags,'--capture-sequence',str(clips[variant]),
                        '--report',str(clips[variant]/'report.json')],validation=False)
                for variant in ('temporal','adaptive','tile'):
                    name=f'quality-b{bench}-{variant}'
                    result=measure(clips['reference'],clips[variant],thresholds,cuts=(119,239,359),spatial_control=clips['control'])
                    result.update(thresholds=thresholds,reference=str(clips['reference']),candidate=str(clips[variant]),
                                  spatial_control=str(clips['control']))
                    (args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
                    contact_sheet(clips['reference'],clips[variant],args.out/(name+'.png'),[60,119,240,280,359,420])
                    results.append({'name':name,'passed':result['passed'],'metrics':result['metrics']})
                    print(('PASS' if result['passed'] else 'FAIL')+': '+name,flush=True)
                negative=measure(clips['reference'],clips['temporal'],thresholds,lag=3,spatial_control=clips['control'])
                (args.out/f'negative-quality-b{bench}.json').write_text(json.dumps(negative,indent=2)+'\n')
                results.append({'name':f'negative-quality-b{bench}','passed':not negative['passed']})
            if args.no_pane:raise SkipPane()
            # F16 ticket 20b: the blended-pane entry -- 20a's pane-room (unlit blended panes over an opaque lit room) with the MetalFX
            # temporal scaler and ticket 20a's reactive mask; reference / control / temporal as benches 1 and 4 (no adaptive or tile
            # variant: they exercise opaque resolve variants), the same thresholds, cuts and lag-3 negative.  Ticket 03's reactive-off
            # and reactive-limit-1 controls are measured and reported beside it (decision 04, owner item B2), never gated.
            pane=['--bench','2','--scene','procedural','--material-scenario','pane-room','--render-path','visibility',
                  '--geometry-path','mesh','--transparency','on']
            clips={}
            for variant,flags in (
                ('reference',['--upscaler','native','--reference-scale','4']),
                ('control',['--upscaler','temporal','--render-scale','.75','--debug-upscaler-reset']),
                ('temporal',['--upscaler','temporal','--render-scale','.75']),
                ('reactive-off',['--upscaler','temporal','--render-scale','.75','--debug-transparency-corrupt','reactive-off']),
                ('reactive-limit-1',['--upscaler','temporal','--render-scale','.75','--debug-transparency-corrupt','reactive-limit-1'])):
                name=f'clip-pane-{variant}';clips[variant]=args.out/name
                run(name,[*pane,'--frames','480','--resolution','320x180','--post','--temporal-script','--no-gpu-timing',*flags,
                    '--capture-sequence',str(clips[variant]),'--report',str(clips[variant]/'report.json')],validation=False)
            for variant in ('temporal','reactive-off','reactive-limit-1'):
                name=f'quality-pane-{variant}'
                result=measure(clips['reference'],clips[variant],thresholds,cuts=(119,239,359),spatial_control=clips['control'])
                result.update(thresholds=thresholds,reference=str(clips['reference']),candidate=str(clips[variant]),
                              spatial_control=str(clips['control']))
                (args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
                contact_sheet(clips['reference'],clips[variant],args.out/(name+'.png'),[60,119,240,280,359,420])
                entry={'name':name,'passed':result['passed'],'metrics':result['metrics']}
                if variant!='temporal':entry['report_only']=True
                results.append(entry)
                if variant=='temporal':print(('PASS' if result['passed'] else 'FAIL')+': '+name,flush=True)
                else:print('REPORT ('+('met' if result['passed'] else 'missed')+'): '+name,flush=True)
            negative=measure(clips['reference'],clips['temporal'],thresholds,lag=3,spatial_control=clips['control'])
            (args.out/'negative-quality-pane.json').write_text(json.dumps(negative,indent=2)+'\n')
            results.append({'name':'negative-quality-pane','passed':not negative['passed']})
        if args.context_quality:
            from temporal_check import measure,contact_sheet
            thresholds=json.loads(Path('tools/testdata/temporal_thresholds.json').read_text())
            for case,shared,temporal_flags in (
                ('exposure',['--auto-exposure','--exposure-script'],[]),
                ('drs-views',['--temporal-views','2'],['--resolution-script','12'])):
                clips={}
                for variant,flags in (
                    ('reference',['--upscaler','native','--reference-scale','4']),
                    ('control',['--upscaler','temporal','--render-scale','.75','--debug-upscaler-reset',*temporal_flags]),
                    ('temporal',['--upscaler','temporal','--render-scale','.75',*temporal_flags])):
                    name=f'{case}-{variant}';clips[variant]=args.out/name
                    run(name,['--bench','1','--scene','procedural','--frames','180','--resolution','320x180','--post',
                        '--temporal-script','--no-gpu-timing',*shared,*flags,'--capture-sequence',str(clips[variant]),
                        '--report',str(clips[variant]/'report.json')],validation=False)
                result=measure(clips['reference'],clips['temporal'],thresholds,cuts=(119,),spatial_control=clips['control'])
                result.update(thresholds=thresholds,reference=str(clips['reference']),candidate=str(clips['temporal']),
                              spatial_control=str(clips['control']))
                (args.out/(case+'-quality.json')).write_text(json.dumps(result,indent=2)+'\n')
                contact_sheet(clips['reference'],clips['temporal'],args.out/(case+'-quality.png'),[29,30,59,60,119,150])
                results.append({'name':case+'-quality','passed':result['passed'],'metrics':result['metrics']})
                print(('PASS' if result['passed'] else 'FAIL')+': '+case+'-quality',flush=True)
    except SkipPane:pass  # --no-pane: the pane entry and everything after it (no --context-quality) are not run
    finally:
        (args.out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    if not results or not all(r['passed'] for r in results if not r.get('report_only')):raise SystemExit(1)

if __name__=='__main__':main()
