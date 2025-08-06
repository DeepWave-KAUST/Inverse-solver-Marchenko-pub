import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import time

from scipy.sparse import csr_matrix, vstack
from scipy.linalg import lstsq, solve
from scipy.sparse.linalg import cg, lsqr
from scipy.signal import convolve, filtfilt

from pylops                            import LinearOperator
from pylops.utils                      import dottest
from pylops.utils.seismicevents        import *
from pylops.basicoperators             import *
from pylops.signalprocessing           import *
from pylops.utils.tapers import taper3d


import logging
from scipy.special import hankel2
from pylops import Diagonal, Identity, Block, BlockDiag, Restriction
from pylops.optimization.solver import cgls
from pylops.optimization.sparsity import FISTA
from pylops.utils.backend import get_array_module, get_module_name, to_cupy_conditional

filename = 'data2_l1'
inputfile = '/home/wangn0e/2022-2023/first_research/dataset/simple_M.npz' 

vel = 2400.0        # velocity
toff = 0.04        # direct arrival time shift
nsmooth = 10        # time window smoothing 
nfmax = 500         # max frequency for MDC (#samples)
nstaper = 11        # source/receiver taper lenght
n_iter = 10         # iterations
nfft=2**11

jr = 1              # subsampling in r
js = 1              # subsampling in s
jt = 1              # subsampling for MDD

igaths = [21, 31, 
          41, 51, 
          61]       # indeces of Angle gathers
nalpha = 41         # number of angles in Angle gathers
plotflag = False

ngath = len(igaths)

inputdata = np.load(inputfile)

# Receivers
r = inputdata['r'][:,::jr]
nr = r.shape[1]
dr = r[0,1]-r[0,0]

# Sources
s = inputdata['s'][:,::js]
ns = s.shape[1]
ds = s[0,1]-s[0,0]

# Density model
rho = inputdata['rho']
z, x = inputdata['z'], inputdata['x']


# time axis
t = inputdata['t']
ot, dt, nt = t[0], t[1]-t[0], len(t)
t2 = np.hstack((-t[::-1], t[1:]))


# Imaging domain
nvsx, nvsz = 108, 38
dvsx, dvsz = 15, 24
vsx = np.arange(nvsx)*dvsx + 705
vsz = np.arange(nvsz)*dvsz + 640
VSX, VSZ = np.meshgrid(vsx, vsz, indexing='ij')

trav_s2 = np.load('/home/wangn0e/2024-2025/FF_pred_inverse_process/12process_new_data/trav_s2.npy')
print('shape of trav_s2',trav_s2.shape)
nt2 = nt*2-1

def fk_bandpass_filter(data, nrec, nt2, dr, dt, FFTop, fmin, fmax, critical=0.95, 
                       vel_sep=1500, ntapersmooth=100, ntapermask=10):
    nffts = (nrec, nt2)
    FFTop = FFT2D(dims=[nrec, nt2], nffts=nffts, sampling=[dr, dt])
    D = FFTop * data.ravel()
    D = D.reshape(nffts)
            
    [Kx, F] = np.meshgrid(FFTop.f1, FFTop.f2, indexing='ij')
    MASKFK = np.abs(Kx) < critical * np.abs(F) / vel_sep
    smooth = np.ones(ntapermask) / ntapermask
    MASKFK = filtfilt(smooth, 1, MASKFK, axis=1)

    # Determine indices for fmin and fmax in the frequency array
    imin = np.argmin(np.abs(FFTop.f2 - fmin))
    imax = np.argmin(np.abs(FFTop.f2 - fmax))
    
    # Apply bandpass filter in frequency range [fmin, fmax]
    MASK = np.zeros_like(D, dtype=np.complex128)
    MASK[:, imin:imax] = 1
    MASK[:, -imax:-imin] = 1
    smooth = np.ones(ntapersmooth) / ntapersmooth
    MASK = filtfilt(smooth, 1, MASK, axis=1)
    MASKAll = MASKFK * MASK

    # Apply the combined mask
    Dfilt = MASKAll * D
    dfilt = FFTop.H * Dfilt.ravel()
    dfilt = np.real(dfilt.reshape(nrec, nt2))
    return dfilt

fmin = 10
fmax = 40
critical = 1.3
ntapermask = 5
ntapersmooth = 100
vel_sep = 0
nffts = (nr, nt2)
FFTop = FFT2D(dims=[nr, nt2], nffts=nffts, sampling=[dr, dt])

## Data loading
for i in range(nvsz):
    f1_inv_minus = np.load(f'{filename}/f1_inv_minus_{i}.npy')

    pfilt = np.zeros((nvsx, nr, nt2))

    for j in range(nvsx):
        pfilt[j] = fk_bandpass_filter(f1_inv_minus[j], nr, nt2, dr, dt, FFTop, fmin, fmax, critical, vel_sep, ntapersmooth, ntapermask)
    
    np.save(f'{filename}/f1_inv_minus_{i}_filt.npy', pfilt)


t0 = time.time()
for i in range(nvsz):
    trav = trav_s2[:,i,:].T
    trav_off = trav - toff 
    trav_off = np.round(trav_off / dt).astype(int)

    w = np.zeros((nr, nvsx, nt))
    for ir in range(nr):
        for ivs in range(nvsx):
            w[ir, ivs, : trav_off[ir, ivs]] = 1
    w = np.concatenate((np.flip(w, axis=-1), w[:, :, 1:]), axis=-1)
    if nsmooth > 0:
        smooth = np.ones(nsmooth) / nsmooth
        w = filtfilt(smooth, 1, w)
    w = to_cupy_conditional(Rtwosided_fft, w)

    f1_inv_minus = np.load(f'{filename}/f1_inv_minus_{i}_filt.npy')
    f1_inv_minus = f1_inv_minus * w.transpose(1, 0, 2)
    
    filename_save = f"{filename}/f1_inv_minus_{i}_filtw.npy"
    np.save(filename_save, f1_inv_minus.astype(np.float32))    
    
    #print('the shape of f1_inv_plus is: ', f1_inv_plus.shape)
  
print('Elapsed time (mins): ', (time.time()- t0) / 60.)









