# env: pymarchenko1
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
from pylops.utils.wavelets             import *
from pylops.utils.seismicevents        import *
from pylops.utils.tapers               import *
from pylops.basicoperators             import *
from pylops.signalprocessing           import *
from pylops.waveeqprocessing.mdd       import *
from pylops.waveeqprocessing.marchenko import *
from pylops.optimization.leastsquares  import *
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

# data
R = inputdata['R'][::js,:, ::jr]
R = 2*R.transpose(0, 2, 1) # R[s, t, r] -> R[s, r, t]

# tapering
taper = taper3d(nt, [ns, nr], [nstaper, nstaper], tapertype='hanning')
R = R*taper

wav = inputdata['wav']
wav_c = np.argmax(wav)


# Imaging domain
nvsx, nvsz = 108, 38
dvsx, dvsz = 15, 24
vsx = np.arange(nvsx)*dvsx + 705
vsz = np.arange(nvsz)*dvsz + 640
VSX, VSZ = np.meshgrid(vsx, vsz, indexing='ij')

trav_s2 = np.load('/home/wangn0e/2024-2025/FF_pred_inverse_process/12process_new_data/trav_s2.npy')
print('shape of trav_s2',trav_s2.shape)
nt2 = nt*2-1


# Add negative time to operators
Rtwosided = np.concatenate((np.zeros((nr, ns, nt-1)), R), axis=-1)
Rtwosided_fft = np.fft.rfft(Rtwosided, 2*nt-1, axis=-1)/np.sqrt(2*nt-1)
Rtwosided_fft = Rtwosided_fft[...,:nfmax]
Rtwosided_fft = Rtwosided_fft.transpose(2, 0, 1) # R[f, r, s]

# Operators
Rop = MDC(Rtwosided_fft, nt=2*nt-1, nv=nvsx, dt=dt, dr=dr, twosided=True, 
          transpose=False, usematmul=False, saveGt=False, dtype='complex64')
R1op = MDC(Rtwosided_fft, nt=2*nt-1, nv=nvsx, dt=dt, dr=dr, twosided=True, 
           transpose=False, usematmul=False, saveGt=False, conj=True, dtype='complex64')
Rollop = Roll((2*nt-1) * nr * nvsx,
              dims=(2*nt-1, nr, nvsx),
              dir=0, shift=-1)

fd_plus = np.load('./fd_plus.npy')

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

    
    f1_inv_minus = np.load(f'{filename}/f1_inv_minus_{i}_filtw.npy')
    f1_inv_plus = Rollop*R1op*f1_inv_minus.transpose(2, 1, 0).ravel()
    f1_inv_plus = f1_inv_plus.reshape(nt2, ns, nvsx).transpose(1, 2, 0)

    
    f1_inv_plus = f1_inv_plus * w + fd_plus[i].transpose(1, 0, 2)
    
    filename_save = f"{filename}/f1_inv_plus{i}.npy"
    np.save(filename_save, f1_inv_plus.astype(np.float32))    
    
    print('the shape of f1_inv_plus is: ', f1_inv_plus.shape)
  
    
print('Elapsed time (mins): ', (time.time()- t0) / 60.)









