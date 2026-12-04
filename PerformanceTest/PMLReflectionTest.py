'''
PMLReflectionTest.py

Measures the spurious reflection of the absorbing layer (split-field PML vs convolutional PML) of the 3D solver.

A small domain (N^3 with its PML) is compared with a large reference domain that has the same source and
sensors, shifted by a margin so the reflections of the reference boundaries arrive after the end of the run.
The difference small - reference at the sensors is the wave reflected by the PML of the small domain.
The source is a short broadband pulse of particle velocity along (1,1,1), off centre, so the layer sees a
range of incidence angles and, in solids, both compressional and shear waves.

Cases: 'water' (fluid), 'solid' (material 0 is a lossless solid, so the PML is solid), 'solidatt' (attenuating
solid). The solver forces the PML cells to material 0, so the solid cases put a solid inside the layer.

usage:
    python PerformanceTest/PMLReflectionTest.py --backend Metal --cases water solid --pml split cpml
    python PerformanceTest/PMLReflectionTest.py --pml cpml --alpha 0 1 --N 64 --ndelta 8 12
    python PerformanceTest/PMLReflectionTest.py --dim 2 --N 160 --long 20000
'''
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HereDir = Path(__file__).resolve().parent
RepoDir = HereDir.parent
sys.path.insert(0, str(RepoDir))

BACKENDS = {'CUDA': 1, 'OpenCL': 2, 'Metal': 3, 'MLX': 4}
MATERIALS = {'water': [1000., 1500., 0., 0., 0.],
             'solid': [1900., 2800., 1400., 0., 0.],
             'solidatt': [1900., 2800., 1400., 30., 60.]}
FREQUENCY = 500e3
PPW = 6


def Run(Case, N, Margin, Steps, PMLType, NDelta, AlphaFactor, Backend, GPU, Dim=3):
    if Dim == 2:
        return Run2D(Case, N, Margin, Steps, PMLType, NDelta, AlphaFactor, Backend, GPU)
    from BabelViscoFDTD.PropagationModel import PropagationModel
    h = 1500. / FREQUENCY / PPW
    MaterialList = np.array([MATERIALS[Case]])
    dt = 0.4 * h / MaterialList[:, 1].max()
    NT = N + 2 * Margin
    t = np.arange(Steps) * dt
    t0 = 3. / FREQUENCY
    Pulse = (np.sin(2 * np.pi * FREQUENCY * (t - t0)) * np.exp(-((t - t0) * FREQUENCY / 1.2) ** 2)).astype(np.float32)
    SourceFunctions = Pulse[np.newaxis, :] * 1e-3

    MaterialMap = np.zeros((NT, NT, NT), np.uint32)
    # source: 2x2x2 cells, one quarter of the way across the interior of the small domain
    s = Margin + NDelta + (N - 2 * NDelta) // 4
    SourceMap = np.zeros((NT, NT, NT), np.uint32)
    SourceMap[s:s + 2, s:s + 2, s:s + 2] = 1
    Ox = np.zeros((NT, NT, NT), np.float32)
    Ox[SourceMap > 0] = 1. / np.sqrt(3.)
    # sensors: every 3rd point of the interior of the small domain, 2 cells away from its PML
    SensorMap = np.zeros((NT, NT, NT), np.uint32)
    a, b = Margin + NDelta + 2, Margin + N - NDelta - 2
    SensorMap[a:b:3, a:b:3, a:b:3] = 1

    Alpha = None if AlphaFactor is None else AlphaFactor * np.pi * FREQUENCY
    PModel = PropagationModel()
    Kw = dict(PMLType=PMLType, CPMLAlphaMax=Alpha) if PMLType == 'cpml' else {}
    t1 = time.time()
    Res = PModel.StaggeredFDTD_3D_with_relaxation(MaterialMap, MaterialList, FREQUENCY, SourceMap, SourceFunctions,
                                                  h, t[-1] + dt / 2, SensorMap, Ox=Ox, Oy=Ox, Oz=Ox,
                                                  NDelta=NDelta, DT=dt, COMPUTING_BACKEND=BACKENDS[Backend],
                                                  DefaultGPUDeviceName=GPU, SILENT=1, TypeSource=0,
                                                  SensorSubSampling=1, SelRMSorPeak=1,
                                                  SelMapsRMSPeakList=['Pressure'],
                                                  SelMapsSensorsList=['Vx', 'Vy', 'Vz', 'Pressure'], **Kw)
    Elapsed = time.time() - t1
    Sensors = Res[0]
    return {k: np.asarray(Sensors[k]) for k in ['Vx', 'Vy', 'Vz', 'Pressure']}, Elapsed


def Run2D(Case, N, Margin, Steps, PMLType, NDelta, AlphaFactor, Backend, GPU):
    '''Same experiment with the 2D solver (source along (1,1))'''
    from BabelViscoFDTD.PropagationModel2D import PropagationModel2D
    h = 1500. / FREQUENCY / PPW
    MaterialList = np.array([MATERIALS[Case]])
    dt = 0.4 * h / MaterialList[:, 1].max()
    NT = N + 2 * Margin
    t = np.arange(Steps) * dt
    t0 = 3. / FREQUENCY
    Pulse = (np.sin(2 * np.pi * FREQUENCY * (t - t0)) * np.exp(-((t - t0) * FREQUENCY / 1.2) ** 2)).astype(np.float32)
    SourceFunctions = Pulse[np.newaxis, :] * 1e-3
    MaterialMap = np.zeros((NT, NT), np.uint32)
    s = Margin + NDelta + (N - 2 * NDelta) // 4
    SourceMap = np.zeros((NT, NT), np.uint32)
    SourceMap[s:s + 2, s:s + 2] = 1
    Ox = np.zeros((NT, NT), np.float32)
    Ox[SourceMap > 0] = 1. / np.sqrt(2.)
    SensorMap = np.zeros((NT, NT), np.uint32)
    a, b = Margin + NDelta + 2, Margin + N - NDelta - 2
    SensorMap[a:b:2, a:b:2] = 1
    Alpha = None if AlphaFactor is None else AlphaFactor * np.pi * FREQUENCY
    Kw = dict(PMLType=PMLType, CPMLAlphaMax=Alpha) if PMLType == 'cpml' else {}
    t1 = time.time()
    Res = PropagationModel2D().StaggeredFDTD_2D_with_relaxation(
        MaterialMap, MaterialList, FREQUENCY, SourceMap, SourceFunctions, h, t[-1] + dt / 2, SensorMap,
        Ox=Ox, Oy=Ox, NDelta=NDelta, DT=dt, COMPUTING_BACKEND=BACKENDS[Backend], DefaultGPUDeviceName=GPU,
        SILENT=1, TypeSource=0, SensorSubSampling=1, SelRMSorPeak=1, SelMapsRMSPeakList=['Pressure'],
        SelMapsSensorsList=['Vx', 'Vy', 'Pressure'], **Kw)
    Elapsed = time.time() - t1
    return {k: np.asarray(Res[0][k]) for k in ['Vx', 'Vy', 'Pressure']}, Elapsed


def Compare(Small, Ref):
    '''Reflection per field in dB: max over time of |small - reference| at each sensor, relative to the peak of
    the reference at that sensor (sensors with less than 1% of the overall peak are ignored); worst sensor and
    95th percentile'''
    Out = {}
    for k in Ref:
        PeakS = np.abs(Ref[k]).max(axis=1)
        Sel = PeakS > 0.01 * PeakS.max()
        R = np.abs(Small[k] - Ref[k]).max(axis=1)[Sel] / PeakS[Sel]
        Out[k] = (20 * np.log10(R.max() + 1e-30), 20 * np.log10(np.percentile(R, 95) + 1e-30))
    return Out


def LongRun(Case, N, Steps, PMLType, NDelta, Alpha, Backend, GPU, Dim=3):
    '''Late-time stability: the field at the sensors must decay once the pulse has left the domain'''
    Small, ts = Run(Case, N, 0, Steps, PMLType, NDelta, Alpha, Backend, GPU, Dim)
    P = Small['Pressure']
    Peak = np.abs(P).max()
    Tail = np.abs(P[:, -Steps // 10:]).max()
    return 20 * np.log10(Tail / Peak + 1e-30), bool(np.all(np.isfinite(P))), ts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--backend', default='Metal', choices=list(BACKENDS))
    p.add_argument('--gpu', default='')
    p.add_argument('--cases', nargs='+', default=['water', 'solid', 'solidatt'], choices=list(MATERIALS))
    p.add_argument('--pml', nargs='+', default=['split', 'cpml'], choices=['split', 'cpml'])
    p.add_argument('--alpha', nargs='+', type=float, default=[1.0],
                   help='CPML alpha_max as a multiple of pi*Frequency (cpml only)')
    p.add_argument('--N', type=int, default=64)
    p.add_argument('--dim', type=int, default=3, choices=[2, 3], help='3D or 2D solver')
    p.add_argument('--ndelta', nargs='+', type=int, default=[12])
    p.add_argument('--steps', type=int, default=0, help='default: time for 2 crossings of the small domain')
    p.add_argument('--long', type=int, default=0, help='also run this many steps and report the late-time level')
    args = p.parse_args()

    for Case in args.cases:
        # dt = 0.4 h / c: the fastest wave crosses one cell every 2.5 steps
        Steps = args.steps or int(2 * args.N * 2.5)
        # reference margin: reflections of the reference boundary must not reach the sensors within Steps
        Margin = int(Steps / 2.5 / 2) + 4
        for NDelta in args.ndelta:
            Ref, tr = Run(Case, args.N, Margin, Steps, 'split', NDelta, None, args.backend, args.gpu, args.dim)
            for PMLType in args.pml:
                for Alpha in (args.alpha if PMLType == 'cpml' else [None]):
                    Small, ts = Run(Case, args.N, 0, Steps, PMLType, NDelta, Alpha, args.backend, args.gpu,
                                    args.dim)
                    for k in Small:
                        assert np.all(np.isfinite(Small[k])), 'non-finite values'
                    R = Compare(Small, Ref)
                    Label = PMLType if Alpha is None else f'{PMLType} a={Alpha:g}'
                    print(f'RESULT {args.dim}D case={Case:8s} N={args.N} NDelta={NDelta:2d} steps={Steps} {Label:14s} '
                          + ' '.join(f'{k}: worst {v[0]:6.1f} p95 {v[1]:6.1f} dB' for k, v in R.items())
                          + f'  ({ts:.1f} s)', flush=True)
                    if args.long:
                        Tail, bFinite, tl = LongRun(Case, args.N, args.long, PMLType, NDelta, Alpha,
                                                    args.backend, args.gpu, args.dim)
                        print(f'LONG   case={Case:8s} N={args.N} NDelta={NDelta:2d} steps={args.long} {Label:14s} '
                              f'last 10% of the run: {Tail:6.1f} dB of the peak, finite={bFinite}', flush=True)


if __name__ == '__main__':
    main()
