'''
FieldStoragePrecision.py

Precision and speed of the reduced-precision field storage prototype (Metal backend) against the
full single-precision mode.

Each mode runs the same scenario (by default the 'bench' scenario of MetalRegressionBenchmark.py: water plus
an attenuating 20-material skull layer, continuous-wave source, BabelBrain-like outputs). The pressure RMS
and peak maps and the sensor signals are compared with a reference, and the time per step with the float32 mode.

Modes are written as STORAGE[:GROUPS]:
    float32            current solver (always run, it is the baseline for timing)
    float32-scaled     float32 storage solved in scaled units (FieldScaling=True), isolates the effect of scaling
    float16, bfloat16  reduced storage of all groups (V, Sigma, R)
    float16:R          reduced storage of some groups only, e.g. float16:R or bfloat16:V,Sigma
    float16/Sigma      stochastic rounding for the groups after '/', e.g. float16/Sigma or float16:V,Sigma/Sigma,R

The reference is the float32 mode, or with --fp64-reference a double-precision run of the CPU backend (taken
from the installed BabelViscoFDTD package; slow, minutes for 128^3 x 1000 steps), which also shows the error
of float32 itself.

usage (use the interpreter of the environment where metalcomputebabel is installed):
    python PerformanceTest/FieldStoragePrecision.py --N 192 --steps 1000
    python PerformanceTest/FieldStoragePrecision.py --N 128 --steps 1000 --fp64-reference --csv precision.csv
    python PerformanceTest/FieldStoragePrecision.py --modes float32 float16 float16:R bfloat16:R --N 256
    python PerformanceTest/FieldStoragePrecision.py --scenario stress      # stress source (TypeSource=2)
    python PerformanceTest/FieldStoragePrecision.py --babelbrain-capture --N 128 --steps 3000 --modes float16 float16/V,Sigma,R

--babelbrain-capture reproduces how BabelBrain captures and post-processes the field
(babel_integration_base.py: UpdateConditions, CreateSensorMap and CalculatePhaseData):
    - the time step is an integer fraction of the period (PPP points per period, rounded as BabelBrain does) and
      the number of steps a multiple of PPP
    - the sensors cover the whole volume beyond the source plane (inside the PML), subsampled to 4-10 samples per
      period, and only the last --cycles periods are recorded (SensorStart), which also restricts the RMS maps
    - the FFT bin closest to the frequency gives the complex pressure map (amplitude *2/N and phase), as in the
      p_complex output of BabelBrain that the phased-array refocusing uses
The complex map is scored by its amplitude, its complex difference and its phase error in degrees in the regions
above -20 and -40 dB of the reference peak.
'''
import argparse
import csv
import os
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

HereDir = Path(__file__).resolve().parent
sys.path.insert(0, str(HereDir.parent))
sys.path.insert(0, str(HereDir))
import MetalRegressionBenchmark as MRB  # noqa: E402

# The CPU backend (used for the FP64 reference) imports its compiled modules by their top-level names when
# PropagationModel is imported; they only exist in the installed package, so its folder goes at the end of the path
INSTALLED_PACKAGE = Path(sysconfig.get_paths()['purelib']) / 'BabelViscoFDTD'
sys.path.append(str(INSTALLED_PACKAGE))

PML = 12  # NDelta used by the runs below
SOURCE_PLANE = 14  # z index of the source plane of MetalRegressionBenchmark._Scenario


def BabelBrainPPP(Frequency, dt):
    '''Points per period as BabelBrain picks them (babel_integration_base.UpdateConditions)'''
    PPP = int(np.ceil(1 / Frequency / dt))
    Special = {31: 32, 34: 35, 23: 24, 71: 72, 74: 75, 79: 80, 47: 48}
    if PPP in Special:
        return Special[PPP]
    return PPP if PPP % 5 == 0 else (PPP // 5 + 1) * 5


def BabelBrainSubSampling(PPP):
    '''Largest divisor of PPP that leaves at least 4 samples per period (babel_integration_base.UpdateConditions)'''
    Div = [x for x in range(1, PPP) if PPP % x == 0 and PPP / x >= 4]
    return Div[-1]


def ApplyBabelBrainCapture(S, NumberCycles):
    '''Changes the scenario S to the time step, steps, sensor volume and sensor window that BabelBrain uses'''
    N1, N2, N3 = S['MaterialMap'].shape
    dt0 = 0.4 * S['SpatialStep'] / S['MaterialList'][:, 1].max()
    PPP = BabelBrainPPP(S['Frequency'], dt0)
    Sub = BabelBrainSubSampling(PPP)
    Steps = int(np.ceil(S['NumberSteps'] / PPP)) * PPP
    if Steps < (NumberCycles + 1) * PPP:
        raise ValueError('too few steps for %i cycles of %i points' % (NumberCycles, PPP))
    SensorMap = np.zeros((N1, N2, N3), np.uint32)
    SensorMap[PML:-PML, PML:-PML, SOURCE_PLANE + 1:-PML] = 1
    S = dict(S, dt=1 / S['Frequency'] / PPP, NumberSteps=Steps, SensorMap=SensorMap,
             Kw=dict(S['Kw'], SensorSubSampling=Sub, SensorStart=(Steps - NumberCycles * PPP) // Sub),
             Capture=dict(PPP=PPP, SubSampling=Sub, Cycles=NumberCycles))
    print(f'BabelBrain capture: PPP={PPP}, dt={S["dt"]:.4g} s, {Steps} steps, sensor subsampling {Sub} '
          f'({PPP // Sub} samples/period), last {NumberCycles} cycles, {int(SensorMap.sum())} sensors')
    return S


def FourierMap(Sensors, IndexSensorMap, Shape, S):
    '''Complex pressure at the frequency from the sensor signals, as BabelBrain's CalculatePhaseData'''
    P, t = Sensors['Pressure'], Sensors['time']
    SamplesPerPeriod = S['Capture']['PPP'] // S['Capture']['SubSampling']
    nT = t.size - t.size % SamplesPerPeriod  # BabelBrain truncates to whole periods
    P, t = P[:, :nT], t[:nT]
    freqs = np.fft.fftfreq(nT, np.diff(t).mean())
    Bin = np.argmin(np.abs(freqs - S['Frequency']))
    F = np.fft.fft(P.astype(np.float64), axis=1)[:, Bin] * 2 / nT
    Flat = np.zeros(int(np.prod(Shape)), np.complex128)
    Flat[IndexSensorMap.astype(np.int64) - 1] = F  # Fortran-order linear index, 1-based
    return Flat.reshape(Shape, order='F')


def ParseMode(Mode):
    '''STORAGE[:GROUPS] -> keyword arguments of StaggeredFDTD_3D_with_relaxation'''
    if Mode == 'float32-scaled':
        return dict(FieldStorage='float32', FieldScaling=True)
    Mode, _, SR = Mode.partition('/')
    Storage, _, Groups = Mode.partition(':')
    Kw = dict(FieldStorage=Storage)
    if Groups:
        Kw['FieldStorageGroups'] = tuple(Groups.split(','))
    if SR:
        Kw['FieldStochasticRounding'] = tuple(SR.split(','))
    return Kw


def Run(S, Backend, GPU_ID, Extra):
    '''Same call as MetalRegressionBenchmark.RunScenario, with extra keyword arguments'''
    from BabelViscoFDTD.PropagationModel import PropagationModel
    ML = S['MaterialList']
    dt = S.get('dt', 0.4 * S['SpatialStep'] / ML[:, 1].max())
    TimeVector = np.arange(S['NumberSteps']) * dt
    Pulse = np.sin(2 * np.pi * S['Frequency'] * TimeVector) * 1e-3
    SourceFunctions = np.vstack([Pulse, 0.5 * Pulse])
    MRB.Timings.clear()
    t0 = time.time()
    Res = PropagationModel().StaggeredFDTD_3D_with_relaxation(
        S['MaterialMap'], ML, S['Frequency'], S['SourceMap'], SourceFunctions, S['SpatialStep'],
        TimeVector[-1] + dt / 2, S['SensorMap'], Ox=S['Ox'], Oy=S['Oy'], Oz=S['Oz'], NDelta=PML, DT=dt,
        COMPUTING_BACKEND=MRB.BACKENDS.get(Backend, 0), DefaultGPUDeviceName=GPU_ID, SILENT=1,
        ReflectorMask=S['ReflectorMask'], **S['Kw'], **Extra)
    Total = time.time() - t0
    return Outputs(Res, S), MRB.Timings.get('_Execution', Total) / S['NumberSteps']


def Outputs(Res, S):
    '''Pressure maps and signals of the solver results'''
    Sensors, Maps = Res[0], Res[2:-1]
    if 'Capture' in S:
        # the volume signals are too large to keep; the Fourier map replaces them
        Map = FourierMap(Sensors, Res[-1]['IndexSensorMap'], S['MaterialMap'].shape, S)
        Out = {'fourier_p': Map[PML:-PML, PML:-PML, SOURCE_PLANE + 1:-PML]}
    else:
        Out = {'sensor_p': Sensors['Pressure']}
    Sel = S['Kw'].get('SelRMSorPeak', 1)
    Names = {1: ['rms'], 2: ['peak'], 3: ['rms', 'peak']}[Sel]
    for Name, M in zip(Names, Maps):
        Out[Name + '_p'] = M['Pressure'][PML:-PML, PML:-PML, PML:-PML]  # interior only
    return Out


def Compare(X, R):
    '''Error metrics of the outputs X against the reference R'''
    M = {}
    for k in R:
        if np.iscomplexobj(R[k]):
            M.update(CompareComplex(k, X[k].astype(np.complex128), R[k].astype(np.complex128)))
            continue
        x, r = X[k].astype(np.float64), R[k].astype(np.float64)
        Peak = np.abs(r).max()
        M[k + ':relL2'] = np.linalg.norm(x - r) / np.linalg.norm(r)
        M[k + ':max/peak'] = np.abs(x - r).max() / Peak
        if k.endswith('_p') and not k.startswith('sensor'):
            M[k + ':focal'] = (np.abs(x).max() - Peak) / Peak
            M[k + ':focal_moved'] = int(np.argmax(np.abs(x)) != np.argmax(np.abs(r)))
            for dB in [20, 40]:
                Region = np.abs(r) > Peak * 10 ** (-dB / 20)
                M[k + f':p99rel>-{dB}dB'] = np.percentile(np.abs(x - r)[Region] / np.abs(r)[Region], 99)
    return M


def CompareComplex(k, x, r):
    '''Amplitude and phase errors of a complex (Fourier) pressure map'''
    M = {}
    Ax, Ar = np.abs(x), np.abs(r)
    Peak = Ar.max()
    M[k + ':relL2'] = np.linalg.norm(x - r) / np.linalg.norm(r)  # complex: amplitude and phase together
    M[k + ':amp_relL2'] = np.linalg.norm(Ax - Ar) / np.linalg.norm(Ar)
    M[k + ':max/peak'] = np.abs(x - r).max() / Peak
    M[k + ':focal'] = (Ax.max() - Peak) / Peak
    M[k + ':focal_moved'] = int(np.argmax(Ax) != np.argmax(Ar))
    Phase = np.degrees(np.abs(np.angle(x * np.conj(r))))  # wrapped phase difference
    M[k + ':focal_deg'] = Phase.ravel()[np.argmax(Ar)]
    for dB in [20, 40]:
        Region = Ar > Peak * 10 ** (-dB / 20)
        M[k + f':amp_p99rel>-{dB}dB'] = np.percentile(np.abs(Ax - Ar)[Region] / Ar[Region], 99)
        M[k + f':deg_p99>-{dB}dB'] = np.percentile(Phase[Region], 99)
        M[k + f':deg_max>-{dB}dB'] = Phase[Region].max()
    # amplitude-weighted RMS phase error over the whole map
    M[k + ':deg_rms_w'] = np.sqrt(np.sum(Ar ** 2 * Phase ** 2) / np.sum(Ar ** 2))
    return M


def Fp64Reference(S, GPU_ID):
    '''Double-precision run of the CPU backend of the installed package'''
    if not list(INSTALLED_PACKAGE.glob('_FDTDStaggered3D_with_relaxation_double*')):
        raise FileNotFoundError('the double precision CPU module is not installed in %s' % INSTALLED_PACKAGE)
    print('Running the FP64 CPU reference (slow)...')
    Out, sPerStep = Run(S, 'CPU', GPU_ID, dict(USE_SINGLE=False))
    print(f'  {1e3 * sPerStep:.1f} ms/step')
    return Out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu', default='', help='substring of the GPU name (default: first device)')
    parser.add_argument('--scenario', default='bench', choices=['bench', 'skull', 'water', 'stress'])
    parser.add_argument('--N', type=int, default=192, help='cubic size of the bench scenario')
    parser.add_argument('--steps', type=int, default=1000, help='time steps')
    parser.add_argument('--modes', nargs='+', default=['float32', 'float32-scaled', 'float16', 'bfloat16'])
    parser.add_argument('--fp64-reference', action='store_true', help='compare with a double precision CPU run')
    parser.add_argument('--repeat', type=int, default=1, help='runs per mode for timing (best is kept)')
    parser.add_argument('--csv', metavar='FILE', help='append the results to this CSV file')
    parser.add_argument('--save', metavar='DIR', help='save the outputs of each mode (npz)')
    parser.add_argument('--babelbrain-capture', action='store_true',
                        help='BabelBrain time step, volume sensors over the last cycles and Fourier amplitude/phase map')
    parser.add_argument('--cycles', type=int, default=2, help='cycles captured at the end (BabelBrain uses 2)')
    parser.add_argument('--no-prepare', action='store_true', help='do not regenerate the kernel files from src/')
    args = parser.parse_args()

    if not args.no_prepare:
        MRB._PrepareKernels()
    MRB._InstallTimers('Metal')
    Info = MRB._EnvironmentInfo('Metal', args.gpu)
    if args.scenario == 'bench':
        Dims = (args.N,) * 3
    else:
        Dims = [d for n, *d in MRB.REGRESSION_SCENARIOS if n == args.scenario][0]
    S = MRB._Scenario(args.scenario, *Dims, NumberSteps=args.steps)
    if args.babelbrain_capture:
        S = ApplyBabelBrainCapture(S, args.cycles)
    Modes = ['float32'] + [m for m in args.modes if m != 'float32']

    Results, Times = {}, {}
    for Mode in Modes:
        Best = np.inf
        for _ in range(args.repeat):
            Out, sPerStep = Run(S, 'Metal', args.gpu, ParseMode(Mode))
            Best = min(Best, sPerStep)
        Results[Mode], Times[Mode] = Out, Best
        print(f'{Mode}: {1e3 * Best:.3f} ms/step')
        if args.save:
            Path(args.save).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(args.save) / f"{args.scenario}_{Dims[0]}_{Mode.replace(':', '_').replace(',', '-').replace('/', '_sr_')}.npz", **Out)

    Reference = Fp64Reference(S, args.gpu) if args.fp64_reference else Results['float32']
    if args.save and args.fp64_reference:
        np.savez_compressed(Path(args.save) / f'{args.scenario}_{Dims[0]}_fp64.npz', **Reference)
    RefName = 'FP64 CPU' if args.fp64_reference else 'float32'

    Rows = []
    for Mode in Modes:
        if Mode == 'float32' and not args.fp64_reference:
            Metrics = {}
        else:
            Metrics = Compare(Results[Mode], Reference)
        Rows.append(dict(mode=Mode, ms_per_step=1e3 * Times[Mode], speedup=Times['float32'] / Times[Mode], **Metrics))

    Keys = [k for k in Rows[-1] if k not in ['mode', 'ms_per_step', 'speedup']]
    print(f"\n{args.scenario} {'x'.join(map(str, Dims))}, {S['NumberSteps']} steps"
          f"{' (BabelBrain capture)' if 'Capture' in S else ''}; errors against {RefName} "
          f"(pressure maps on the interior, relative to the reference peak)")
    Head = f"{'mode':24s} {'ms/step':>8s} {'speedup':>8s}"
    Short = {'relL2': 'relL2', 'max/peak': 'max/pk', 'focal': 'focal', 'focal_moved': 'moved',
             'p99rel>-20dB': 'p99>-20dB', 'p99rel>-40dB': 'p99>-40dB', 'amp_relL2': 'ampL2',
             'amp_p99rel>-20dB': 'amp>-20dB', 'amp_p99rel>-40dB': 'amp>-40dB', 'focal_deg': 'focal°',
             'deg_p99>-20dB': 'p99°>-20dB', 'deg_p99>-40dB': 'p99°>-40dB', 'deg_max>-20dB': 'max°>-20dB',
             'deg_max>-40dB': 'max°>-40dB', 'deg_rms_w': 'rms° w'}
    for k in Keys:
        Head += f" {k.split(':')[0].replace('_p', '') + ' ' + Short[k.split(':')[1]]:>17s}"
    print(Head)
    for R in Rows:
        Line = f"{R['mode']:24s} {R['ms_per_step']:8.3f} {R['speedup']:8.2f}"
        for k in Keys:
            v = R.get(k)
            Line += f" {'':>17s}" if v is None else (f" {v:17d}" if isinstance(v, int) else f" {v:17.2e}")
        print(Line)

    if args.csv:
        Fields = ['date', 'cpu', 'branch', 'commit', 'scenario', 'dims', 'steps', 'reference'] + list(Rows[-1].keys())
        CsvName = args.csv
        if os.path.isfile(CsvName):
            with open(CsvName, newline='') as f:
                if next(csv.reader(f), []) != Fields:  # other columns (e.g. capture mode): use a sibling file
                    CsvName = str(Path(CsvName).with_suffix('')) + ('_capture' if 'Capture' in S else '_other') + '.csv'
        bNew = not os.path.isfile(CsvName)
        with open(CsvName, 'a', newline='') as f:
            W = csv.DictWriter(f, fieldnames=Fields, extrasaction='ignore')
            if bNew:
                W.writeheader()
            for R in Rows:
                W.writerow(dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), cpu=Info.get('cpu', ''),
                                branch=Info.get('branch', ''), commit=Info.get('commit', ''), scenario=args.scenario,
                                dims='x'.join(map(str, Dims)), steps=S['NumberSteps'],
                                reference=RefName + (' (BabelBrain capture)' if 'Capture' in S else ''), **R))
        print('Results appended to', CsvName)


if __name__ == '__main__':
    main()
