'''
MetalRooflineProfile.py

Roofline / GPU-counter profiling of the Metal backend of BabelViscoFDTD, built on the 'bench'
scenario of MetalRegressionBenchmark.py (water + attenuating multi-material skull layer,
BabelBrain-like outputs).

It answers one question: how far is each kernel from the memory-bandwidth and FP32 limits of
the GPU? Three levels, from cheap to detailed:

1. Roofline (default, no Xcode needed)
   - measures the achievable memory bandwidth (copy and 3-read/1-write streams) and FP32 FMA
     throughput of the GPU with small probe kernels;
   - runs the benchmark and divides a traffic/flop model of the kernels by the measured time
     per step: effective GB/s, GFLOP/s, arithmetic intensity, and the gap to the roofline.
   The traffic model counts the compulsory DRAM traffic (each array read/written once per
   step, perfect reuse of neighbours in caches), so effective GB/s is a lower bound of the real
   traffic. The per-cell numbers (see MODEL below) were counted by hand from src/StressKernel.h
   and src/ParticleKernel.h; edit them if the kernels change.

2. Per-kernel timeline (--trace, needs Xcode command line tools)
   Runs the benchmark under `xctrace` (Metal System Trace + Metal GPU Counters instruments),
   exports the shader timeline and reports the duration of each kernel, and the effective
   bandwidth of the MAIN_1 (interior) kernels. The timeline is sampled (not every dispatch is
   recorded), which is fine for mean durations. Use --serial to stop the PML and MAIN kernels
   from overlapping, so each duration belongs to one kernel.
   xctrace cannot choose a GPU counter set from the command line: if you save an Instruments
   template with a counter set selected (e.g. Performance Limiters or Memory Bandwidth), pass it
   with --template and any named counters found in the trace are summarized too.

3. Full hardware counters (--capture)
   Records a GPU frame capture (.gputrace) of a few time steps. Open it in Xcode and use the
   Counters / Performance views for per-dispatch limiters, bandwidth, occupancy, ALU use, etc.

usage (use the interpreter of the environment where metalcomputebabel is installed):
    python PerformanceTest/MetalRooflineProfile.py --bench 192 256
    python PerformanceTest/MetalRooflineProfile.py --bench 256 --trace --serial
    python PerformanceTest/MetalRooflineProfile.py --bench 192 --capture --steps 8
    python PerformanceTest/MetalRooflineProfile.py --bench 256 --json results.json
'''
import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import sysconfig
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HereDir = Path(__file__).resolve().parent
RepoDir = HereDir.parent
sys.path.insert(0, str(RepoDir))
sys.path.insert(0, str(HereDir))
import MetalRegressionBenchmark as MRB  # noqa: E402

PML_THICKNESS = 12  # MRB.RunScenario uses NDelta=12

#######################################################################################################
# Traffic / flop model per cell and per time step (FP32 / uint32 = 4 bytes per word).
# words: compulsory DRAM words (read + write), flops: hand count (a division counts as 1 flop)
# Interior cells are classified by their own material; interface effects are ignored.
#######################################################################################################
MODEL = {
    'stress': {
        # Vx,Vy,Vz read (3) + MaterialMap (1) + Pressure rw (2) + Sigma_xx/yy/zz rw (6)
        'base':            dict(words=12, flops=55),
        # Rxx,Ryy,Rzz rw, when the material has attenuation
        'attenuation':     dict(words=6,  flops=45),
        # Sigma_xy/xz/yz rw + rigidity harmonic means, when the material has shear
        'shear':           dict(words=6,  flops=90),
        # Rxy,Rxz,Ryz rw, when the material has shear and attenuation
        'shear_attenuation': dict(words=6, flops=35),
        # PML cell: V read (3) + MaterialMap (1) + 9 normal split fields rw (18) + 3 normal writes
        # + 6 shear split fields rw (12) + 3 shear writes
        'pml':             dict(words=40, flops=150),
        # per selected RMS/peak map: RMS rw (2) + peak read (1), the peak write is rare
        'rms_peak_map':    dict(words=3,  flops=3),
    },
    'particle': {
        # Sigma (6 arrays) read + MaterialMap (1) + Vx,Vy,Vz rw (6)
        'base':            dict(words=13, flops=66),
        # SourceMap read, while the source is active (whole run in the bench scenario)
        'source':          dict(words=1,  flops=0),
        # PML cell: Sigma read (6) + MaterialMap (1) + 9 split fields rw (18) + 3 V writes
        'pml':             dict(words=28, flops=90),
    },
}
BYTES_PER_WORD = 4


def CellCounts(S, PML=PML_THICKNESS):
    '''Number of interior cells of each material class and number of PML cells'''
    MM = S['MaterialMap']
    ML = S['MaterialList']
    Interior = MM[PML:-PML, PML:-PML, PML:-PML]
    Count = np.bincount(Interior.ravel(), minlength=ML.shape[0])
    Shear = ML[:, 2] > 0
    Atten = (ML[:, 3] > 0) | (ML[:, 4] > 0)
    C = dict(interior=int(Interior.size), pml=int(MM.size - Interior.size),
             shear=int(Count[Shear].sum()), attenuation=int(Count[Atten].sum()),
             shear_attenuation=int(Count[Shear & Atten].sum()))
    return C


def KernelModel(S, NumberRMSPeakMaps):
    '''Bytes and flops per time step of the MAIN_1 and PML kernels, from MODEL and the cell counts'''
    C = CellCounts(S)
    St, Pa = MODEL['stress'], MODEL['particle']
    Res = {}
    w = (St['base']['words'] + NumberRMSPeakMaps * St['rms_peak_map']['words']) * C['interior']
    f = (St['base']['flops'] + NumberRMSPeakMaps * St['rms_peak_map']['flops']) * C['interior']
    for k in ['attenuation', 'shear', 'shear_attenuation']:
        w += St[k]['words'] * C[k]
        f += St[k]['flops'] * C[k]
    Res['MAIN_1_StressKernel'] = dict(bytes=w * BYTES_PER_WORD, flops=f, cells=C['interior'])
    w = (Pa['base']['words'] + Pa['source']['words']) * C['interior']
    f = Pa['base']['flops'] * C['interior']
    Res['MAIN_1_ParticleKernel'] = dict(bytes=w * BYTES_PER_WORD, flops=f, cells=C['interior'])
    Res['PML_StressKernels'] = dict(bytes=St['pml']['words'] * C['pml'] * BYTES_PER_WORD,
                                    flops=St['pml']['flops'] * C['pml'], cells=C['pml'])
    Res['PML_ParticleKernels'] = dict(bytes=Pa['pml']['words'] * C['pml'] * BYTES_PER_WORD,
                                      flops=Pa['pml']['flops'] * C['pml'], cells=C['pml'])
    Res['step'] = dict(bytes=sum(v['bytes'] for v in Res.values()),
                       flops=sum(v['flops'] for v in Res.values()),
                       cells=int(S['MaterialMap'].size))
    return Res, C

#######################################################################################################
# Probes of achievable bandwidth and FP32 throughput
#######################################################################################################
PROBE_SRC = '''
#include <metal_stdlib>
using namespace metal;
kernel void probe_copy(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],
                       uint id [[thread_position_in_grid]])
{ b[id] = a[id]; }
kernel void probe_triad(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],
                        device const float4 *c [[buffer(2)]], device const float4 *d [[buffer(3)]],
                        uint id [[thread_position_in_grid]])
{ b[id] = a[id] + 0.5f * c[id] - 0.25f * d[id]; }
kernel void probe_fma(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],
                      uint id [[thread_position_in_grid]])
{
    float4 x0 = a[id & 1023u], x1 = x0 + 1.0f, x2 = x0 + 2.0f, x3 = x0 + 3.0f;
    const float4 m = float4(0.9999f), c = float4(1e-4f);
    for (int n = 0; n < FMA_ITER; n++) {
        x0 = fma(x0, m, c); x1 = fma(x1, m, c); x2 = fma(x2, m, c); x3 = fma(x3, m, c);
    }
    b[id] = x0 + x1 + x2 + x3;
}
'''
FMA_ITER = 2048


def _TimeDispatches(dev, Fn, Buffers, Count, Repeats):
    dev.batch_begin(Buffers, False)
    dev.batch_dispatch(Fn, Count, 0, 0)  # warm-up
    dev.batch_commit()
    dev.batch_wait(0)
    Best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        dev.batch_begin(Buffers, False)
        for _ in range(Repeats):
            dev.batch_dispatch(Fn, Count, 0, 0)
        dev.batch_commit()
        dev.batch_wait(0)
        Best = min(Best, (time.perf_counter() - t0) / Repeats)
    return Best


def RunProbes(GPU_ID, SizeMB=512):
    import metalcomputebabel as mc
    Index = 0
    for n, d in enumerate(mc.get_devices()):
        if GPU_ID in d.deviceName:
            Index = n
            break
    dev = mc.Device(Index)
    prg = dev.kernel(PROBE_SRC.replace('FMA_ITER', str(FMA_ITER)))
    N4 = SizeMB * 1024 * 1024 // 16  # float4 elements per buffer
    Bufs = [dev.buffer(np.full(N4 * 4, 1.0, np.float32)) for _ in range(4)]
    Res = {}
    t = _TimeDispatches(dev, prg.function('probe_copy'), tuple(Bufs[:2]), N4, 10)
    Res['copy_GBs'] = 2 * N4 * 16 / t / 1e9
    t = _TimeDispatches(dev, prg.function('probe_triad'), tuple(Bufs), N4, 10)
    Res['triad_GBs'] = 4 * N4 * 16 / t / 1e9
    NThreads = 1 << 22
    t = _TimeDispatches(dev, prg.function('probe_fma'), tuple(Bufs[:2]), NThreads, 3)
    Res['fma_TFLOPs'] = NThreads * FMA_ITER * 4 * 4 * 2 / t / 1e12
    Res['buffer_MB'] = SizeMB
    del Bufs
    return Res

#######################################################################################################
# Benchmark run (optionally with serial dispatches, or inside a GPU capture)
#######################################################################################################
class _SerialDevice:
    '''Proxy of metalcomputebabel.Device that opens every batch as non-concurrent'''
    def __init__(self, dev):
        self._dev = dev

    def batch_begin(self, buffers, concurrent=False):
        return self._dev.batch_begin(buffers, False)

    def __getattr__(self, name):
        return getattr(self._dev, name)


def _InstallSerial():
    from BabelViscoFDTD import StaggeredFDTD_3D_With_Relaxation_METAL as Mod
    Cls = Mod.StaggeredFDTD_3D_With_Relaxation_METAL_MetalCompute
    Orig = Cls._PostInitScript

    def Wrapper(self, *a, **kw):
        Res = Orig(self, *a, **kw)
        self.ctx = _SerialDevice(self.ctx)
        return Res
    Cls._PostInitScript = Wrapper


def _FindCaptureLib():
    Candidates = [Path(sysconfig.get_paths()['purelib']) / 'BabelViscoFDTD' / 'tools' / 'libBabelMetal.dylib',
                  RepoDir / 'BabelViscoFDTD' / 'tools' / 'libBabelMetal.dylib']
    Candidates += [Path(p) for p in glob.glob(str(RepoDir / 'build' / 'lib*' / 'BabelViscoFDTD' / 'tools' / 'libBabelMetal.dylib'))]
    for c in Candidates:
        if c.is_file():
            return c
    raise FileNotFoundError('libBabelMetal.dylib not found (install BabelViscoFDTD or build it), searched: %s'
                            % [str(c) for c in Candidates])


def ScenarioModel(S):
    NumberMaps = len(S['Kw']['SelMapsRMSPeakList'])
    return KernelModel(S, NumberMaps)


def RunBench(N, Steps, GPU_ID, Capture=False):
    S = MRB._Scenario('bench', N, N, N, NumberSteps=Steps)
    MRB.Timings.clear()
    if Capture:
        import ctypes
        Lib = ctypes.CDLL(str(_FindCaptureLib()))
        os.environ['__BabelMetalDevice'] = GPU_ID
        Lib.StartCapture()
    try:
        _, Total = MRB.RunScenario(S, 'Metal', GPU_ID)
    finally:
        if Capture:
            Lib.Stopcapture()
    Exe = MRB.Timings.get('_Execution', np.nan)
    Model, Cells = ScenarioModel(S)
    return dict(N=N, steps=Steps, execution_s=Exe, total_s=Total, s_per_step=Exe / Steps,
                model=Model, cells=Cells)


def RooflineReport(B, P):
    Step = B['model']['step']
    t = B['s_per_step']
    BW = Step['bytes'] / t / 1e9
    GF = Step['flops'] / t / 1e9
    AI = Step['flops'] / Step['bytes']
    Ridge = P['fma_TFLOPs'] * 1e3 / P['triad_GBs']
    tRoof = max(Step['bytes'] / (P['triad_GBs'] * 1e9), Step['flops'] / (P['fma_TFLOPs'] * 1e12))
    C = B['cells']
    R = dict(N=B['N'], steps=B['steps'], ms_per_step=1e3 * t, Mcells_per_s=Step['cells'] / t / 1e6,
             model_MB_per_step=Step['bytes'] / 1e6, model_bytes_per_cell=Step['bytes'] / Step['cells'],
             model_flops_per_cell=Step['flops'] / Step['cells'], arithmetic_intensity=AI,
             ridge_point=Ridge, effective_GBs=BW, pct_of_triad_bw=100 * BW / P['triad_GBs'],
             GFLOPs=GF, pct_of_fma_peak=100 * GF / (P['fma_TFLOPs'] * 1e3),
             time_over_roofline=t / tRoof,
             fraction_pml=C['pml'] / Step['cells'], fraction_skull_interior=C['shear'] / max(C['interior'], 1))
    print(f"\nN={B['N']}^3, {B['steps']} steps: {R['ms_per_step']:.3f} ms/step, {R['Mcells_per_s']:.0f} Mcells/s"
          f"  (PML cells {100 * R['fraction_pml']:.0f}%, skull {100 * R['fraction_skull_interior']:.0f}% of interior)")
    print(f"  model traffic {R['model_bytes_per_cell']:.0f} B/cell/step, {R['model_flops_per_cell']:.0f} flop/cell/step, "
          f"arithmetic intensity {AI:.2f} flop/B (ridge point {Ridge:.1f} flop/B)")
    print(f"  effective bandwidth >= {BW:.0f} GB/s ({R['pct_of_triad_bw']:.0f}% of measured triad), "
          f"{GF:.0f} GFLOP/s ({R['pct_of_fma_peak']:.1f}% of measured FMA peak)")
    print(f"  {'MEMORY' if AI < Ridge else 'COMPUTE'}-bound by the model; measured time is "
          f"{R['time_over_roofline']:.2f}x the roofline time")
    return R

#######################################################################################################
# xctrace recording and parsing
#######################################################################################################
def _Rows(Path_):
    '''Rows of an xctrace export table, resolving the id/ref compression of xctrace XML'''
    Cache = {}
    Cols = None
    for _, el in ET.iterparse(Path_, events=('end',)):
        if el.tag == 'schema':
            Cols = [c.findtext('mnemonic') for c in el.findall('col')]
        elif el.tag == 'row':
            Vals = []
            for c in el:
                if 'ref' in c.attrib:
                    Vals.append(Cache.get(c.attrib['ref'], (None, None)))
                    continue
                v = (c.text, c.attrib.get('fmt'))
                if 'id' in c.attrib:
                    Cache[c.attrib['id']] = v
                for s in c.iter():  # register nested ids (e.g. process / thread structures)
                    if s is not c and 'id' in s.attrib:
                        Cache[s.attrib['id']] = (s.text, s.attrib.get('fmt'))
                Vals.append(v)
            yield dict(zip(Cols, Vals))
            el.clear()


def _Export(Trace, Schema, Out, Extra=''):
    XPath = f'/trace-toc/run[@number="1"]/data/table[@schema="{Schema}"{Extra}]'
    with open(Out, 'w') as f:
        subprocess.run(['xcrun', 'xctrace', 'export', '--input', str(Trace), '--xpath', XPath],
                       stdout=f, check=True)
    return Out


def RecordTrace(args, OutDir):
    OutDir.mkdir(parents=True, exist_ok=True)
    Trace = OutDir / f"bench_{args.bench[0]}_{time.strftime('%Y%m%d_%H%M%S')}.trace"
    # xctrace resolves a bare 'python' through PATH, so the resolved interpreter is launched explicitly
    Py = os.path.realpath(sys.executable)
    Child = [Py, str(Path(__file__).resolve()), '--child', '--gpu', args.gpu, '--steps', str(args.steps),
             '--bench', str(args.bench[0])] + (['--serial'] if args.serial else []) + (['--no-prepare'])
    Cmd = ['xcrun', 'xctrace', 'record', '--template', args.template, '--instrument', 'Metal GPU Counters',
           '--output', str(Trace), '--no-prompt', '--target-stdout', '-', '--launch', '--'] + Child
    print('Recording:', ' '.join(Cmd))
    subprocess.run(Cmd, check=True)
    return Trace


def SummarizeTrace(Trace, B, OutDir):
    Intervals = _Export(Trace, 'metal-shader-profiler-intervals', OutDir / 'shader_intervals.xml')
    Agg = collections.defaultdict(list)
    TStart, TEnd = np.inf, 0
    for r in _Rows(Intervals):
        Proc = r.get('process', (None, None))[1] or ''
        if 'python' not in Proc.lower():
            continue
        Name = re.sub(r'\s*\(\d+\)$', '', r['name'][0] or '')
        Start, Dur = int(r['start'][0]), int(r['duration'][0])
        Agg[Name].append(Dur)
        TStart, TEnd = min(TStart, Start), max(TEnd, Start + Dur)
    if not Agg:
        print('No shader intervals of the python process were found in the trace')
        return {}
    Summary = {}
    print(f"\nShader timeline (sampled dispatches), N={B['N']}^3")
    print(f"  {'kernel':28s} {'samples':>8s} {'mean us':>9s} {'median us':>10s} {'model MB':>9s} {'eff. GB/s':>10s}")
    Model = B['model']
    for Name, D in sorted(Agg.items(), key=lambda x: -np.mean(x[1])):
        D = np.array(D) / 1e3  # ns -> us
        Row = dict(samples=len(D), mean_us=float(D.mean()), median_us=float(np.median(D)))
        MB, BW = '', ''
        if Name in Model:
            Row['model_MB'] = Model[Name]['bytes'] / 1e6
            Row['effective_GBs'] = Model[Name]['bytes'] / (np.median(D) * 1e-6) / 1e9
            Row['GFLOPs'] = Model[Name]['flops'] / (np.median(D) * 1e-6) / 1e9
            MB, BW = f"{Row['model_MB']:.1f}", f"{Row['effective_GBs']:.0f}"
        print(f"  {Name:28s} {len(D):8d} {Row['mean_us']:9.1f} {Row['median_us']:10.1f} {MB:>9s} {BW:>10s}")
        Summary[Name] = Row
    for Kind in ['Stress', 'Particle']:  # PML kernels together (rougher model than the interior one)
        D = [np.median(v) / 1e3 for k, v in Agg.items() if k.startswith('PML_') and k.endswith(Kind + 'Kernel')]
        M = Model.get(f'PML_{Kind}Kernels')
        if D and M:
            BW = M['bytes'] / (sum(D) * 1e-6) / 1e9
            print(f"  {'PML (all) ' + Kind:28s} {'':8s} {'':9s} {sum(D):10.1f} {M['bytes'] / 1e6:9.1f} {BW:10.0f}")
            Summary[f'PML_{Kind}Kernels'] = dict(sum_median_us=float(sum(D)), model_MB=M['bytes'] / 1e6,
                                                 effective_GBs=BW)

    # named GPU counters, if the template recorded a counter set
    Names = {}
    for Extra in ['', ' and @counter-profile="3"', ' and @counter-profile="0"']:
        try:
            for r in _Rows(_Export(Trace, 'gpu-counter-info', OutDir / 'counter_info.xml', Extra)):
                Names[r['counter-id'][0]] = r['name'][0]
        except subprocess.CalledProcessError:
            pass
    Values = collections.defaultdict(list)
    for r in _Rows(_Export(Trace, 'gpu-counter-value', OutDir / 'counter_values.xml')):
        t = int(r['timestamp'][0])
        if TStart <= t <= TEnd:
            Values[r['counter-id'][0]].append(float(r['value'][0]))
    Useful = {k: v for k, v in Values.items() if np.max(v) > 0}
    if Useful:
        print('\nGPU counters during the benchmark (mean / max)')
        for k, v in Useful.items():
            print(f"  {Names.get(k, 'counter ' + str(k)):40s} {np.mean(v):10.2f} {np.max(v):10.2f}")
            Summary['counter:' + Names.get(k, str(k))] = dict(mean=float(np.mean(v)), max=float(np.max(v)))
    else:
        print('\nNo non-zero GPU counters in the trace (xctrace records only the default set from the command line;'
              ' save an Instruments template with a counter set and pass it with --template, or use --capture)')
    for f in OutDir.glob('*.xml'):
        f.unlink()
    return Summary

#######################################################################################################


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu', default='', help='substring of the GPU name (default: first device)')
    parser.add_argument('--bench', nargs='+', type=int, default=[192], metavar='N', help='cubic domain sizes')
    parser.add_argument('--steps', type=int, default=400, help='time steps per run')
    parser.add_argument('--probe-mb', type=int, default=512, help='buffer size of the bandwidth probes')
    parser.add_argument('--trace', action='store_true', help='record the first --bench size with xctrace')
    parser.add_argument('--serial', action='store_true', help='no overlap of PML and MAIN kernels (clean per-kernel times)')
    parser.add_argument('--template', default='Metal System Trace', help='xctrace template name or .tracetemplate file')
    parser.add_argument('--capture', action='store_true', help='record a .gputrace of the first --bench size for Xcode')
    parser.add_argument('--out', default=str(HereDir / 'profiles'), help='folder for traces and captures')
    parser.add_argument('--json', metavar='FILE', help='write all results to this JSON file')
    parser.add_argument('--no-prepare', action='store_true', help='do not regenerate the kernel files from src/')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not args.no_prepare:
        MRB._PrepareKernels()
    MRB._InstallTimers('Metal')
    if args.serial:
        _InstallSerial()

    if args.child:  # run inside xctrace: benchmark only
        B = RunBench(args.bench[0], args.steps, args.gpu)
        print(f"CHILD N={B['N']} ms/step={1e3 * B['s_per_step']:.3f}")
        return

    OutDir = Path(args.out)
    Info = MRB._EnvironmentInfo('Metal', args.gpu)
    Results = dict(environment=Info, serial=args.serial, model=MODEL)

    if args.capture:
        if os.environ.get('METAL_CAPTURE_ENABLED') != '1':
            # Metal reads this variable when the process starts, so the script is started again with it
            os.execvpe(sys.executable, [sys.executable] + sys.argv,
                       dict(os.environ, METAL_CAPTURE_ENABLED='1'))
        OutDir.mkdir(parents=True, exist_ok=True)
        os.chdir(OutDir)  # the capture is written to ./frameCapture.gputrace
        if Path('frameCapture.gputrace').exists():
            raise FileExistsError(f'{OutDir}/frameCapture.gputrace exists, rename or delete it first')
        B = RunBench(args.bench[0], args.steps, args.gpu, Capture=True)
        print(f"\nCapture of {args.steps} steps at N={args.bench[0]}^3 saved in {OutDir}/frameCapture.gputrace;"
              " open it in Xcode (Counters / Performance views)")
        return

    print('Measuring achievable bandwidth and FP32 throughput...')
    P = RunProbes(args.gpu, args.probe_mb)
    print(f"  copy {P['copy_GBs']:.0f} GB/s, triad (3 reads + 1 write) {P['triad_GBs']:.0f} GB/s, "
          f"FMA {P['fma_TFLOPs']:.2f} TFLOP/s")
    Results['probes'] = P
    Results['runs'] = []
    for N in args.bench:
        RunBench(min(N, 96), 20, args.gpu)  # warm-up: kernel compilation and buffer allocation paths
        B = RunBench(N, args.steps, args.gpu)
        Results['runs'].append(dict(roofline=RooflineReport(B, P), model=B['model'], cells=B['cells']))

    if args.trace:
        Model, Cells = ScenarioModel(MRB._Scenario('bench', args.bench[0], args.bench[0], args.bench[0],
                                                   NumberSteps=args.steps))
        B = dict(N=args.bench[0], model=Model, cells=Cells)
        Trace = RecordTrace(args, OutDir)
        Results['trace'] = dict(file=str(Trace), N=args.bench[0], kernels=SummarizeTrace(Trace, B, OutDir))
        print('Trace kept in', Trace, '(open it with Instruments for the full timeline)')

    if args.json:
        with open(args.json, 'w') as f:
            json.dump(Results, f, indent=2, default=float)
        print('Results written to', args.json)


if __name__ == '__main__':
    main()
