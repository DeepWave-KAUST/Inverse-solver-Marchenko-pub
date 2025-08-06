import os
import warnings
warnings.filterwarnings('ignore')

import time
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp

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
from pylops.optimization.leastsquares  import *
from subroutine.anglegather import AngleGather
from subroutine.marchenko_imaging import *

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


inputfile = '/home/wangn0e/2022-2023/first_research/dataset/simple_M.npz' 

vel = 2400.0        # velocity
vel_s = 2400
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

# trav_s2 = np.load('trav_s2_full.npy')

# %%
nt2 = nt*2-1


def imaging_depth_level(ivsz, nvsz, vsx, vsz, r, nr, dr, nt, dt, vel, toff, nsmooth, wav, R):
    print('Working on %d/%d' % (ivsz, nvsz))
    nvsx = len(vsx)
    
    file_path = f"/home/wangn0e/2024-2025/FF_pred_inverse_process/14arrange_data_for_imaging/data2_l1/f1_inv_minus_{ivsz}_filtw.npy"
    f1_inv_minus = np.load(file_path)
    
    file_path1 = f"/home/wangn0e/2024-2025/FF_pred_inverse_process/14arrange_data_for_imaging/data2_l1/f1_inv_plus{ivsz}.npy"
    f1_inv_plus = np.load(file_path1)
    
    
    MarchenkoWM = Marchenko(R, dt=dt, dr=dr, nfmax=nfmax, wav=wav,
                            toff=toff, nsmooth=nsmooth)
    g_inv_minus, g_inv_plus = MarchenkoWM.apply_multiplepoints(f1_inv_minus,f1_inv_plus, nvsx)
                                         
    dvsx = vsx[1] - vsx[0]
    ngath = len(igaths)                                    
        
    # MDD 
    Rmck = MDD(g_inv_plus[:, :, nt-1:][:, :, ::jt], g_inv_minus[:, :, nt-1:][:, :, ::jt], 
               dt=jt*dt, dr=dvsx, twosided=True, adjoint=False, psf=False, wav=wav[wav_c-60:wav_c+60],
               nfmax=nfmax, dtype='complex64', dottest=False, **dict(iter_lim=10, show=0))
    
    
    # Images
    imck = np.diag(Rmck[:, :, nt-1])
    
    # Angle gathers
    amck = np.zeros((ngath, nalpha))

    for i, igath in enumerate(igaths):
        amck[i], _, _ = AngleGather(Rmck.transpose(2, 0, 1), nvsx, nalpha, 
                                         dt*jt, dvsx, igath, vel_s, plotflag=False)
    print('Done %d/%d' % (ivsz, nvsz))
     
    return imck, amck


# Marchenko redatuming

nprocs = 7 #mp.cpu_count()
print("%d workers available" %nprocs)

# let's create a pool of workers
pool = mp.Pool(processes=nprocs)

t0 = time.time()
results = pool.starmap(imaging_depth_level, [(ivsz, nvsz, vsx, vsz, r, nr, dr, 
                                              nt, dt, vel, toff, nsmooth, wav, R) for ivsz in range(nvsz)])
print('Elapsed time (mins): ', (time.time()- t0) / 60.)                                                              


imck = np.vstack([results[ivsz][0] for ivsz in range(nvsz)])
amck = np.concatenate([results[ivsz][1][:, np.newaxis, :] for ivsz in range(nvsz)], axis=1)


np.savez_compressed('imaging',imck=imck,amck=amck)

















