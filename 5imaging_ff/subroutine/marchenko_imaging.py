import logging
import warnings
import numpy as np

from scipy.signal import filtfilt
from scipy.sparse.linalg import lsqr
from scipy.special import hankel2
from pylops.utils import dottest as Dottest
from pylops import Diagonal, Identity, Block, BlockDiag, Restriction
from pylops.waveeqprocessing.mdd import MDC
from pylops.waveeqprocessing.marchenko import directwave
from pylops.optimization.solver import cgls
from pylops.optimization.sparsity import FISTA
from pylops.utils.backend import get_array_module, get_module_name, \
    to_cupy_conditional

logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.WARNING)


class Marchenko():
    
    def __init__(self, R, dt=0.004, nt=None, dr=1.,
                 nfmax=None, wav=None, toff=0.0, nsmooth=10,
                 dtype='float64', saveRt=True, prescaled=False,
                 isava=None, S=None):
        # Save inputs into class
        self.dt = dt
        self.dr = dr
        self.wav = wav
        self.toff = toff
        self.nsmooth = nsmooth
        self.saveRt = saveRt
        self.prescaled = prescaled
        self.isava = isava
        self.S = S
        self.dtype = dtype
        self.explicit = False
        self.ncp = get_array_module(R)

        # Infer dimensions of R
        if not np.iscomplexobj(R):
            self.ns, self.nr, self.nt = R.shape
            self.nfmax = nfmax
        else:
            self.ns, self.nr, self.nfmax = R.shape
            self.nt = nt
            if nt is None:
                logging.error('nt must be provided as R is in frequency')
        self.nt2 = int(2*self.nt-1)
        self.t = np.arange(self.nt)*self.dt

        # Fix nfmax to be at maximum equal to half of the size of fft samples
        if self.nfmax is None or self.nfmax > np.ceil((self.nt2 + 1) / 2):
            self.nfmax = int(np.ceil((self.nt2+1)/2))
            logging.warning('nfmax set equal to (nt+1)/2=%d', self.nfmax)

        # Add negative time to reflection data and convert to frequency
        if not np.iscomplexobj(R):
            Rtwosided = np.concatenate((R, self.ncp.zeros((self.ns, self.nr,
                                                           self.nt - 1),
                                                          dtype=R.dtype)),
                                       axis=-1)
            Rtwosided_fft = np.fft.rfft(Rtwosided, self.nt2,
                                        axis=-1) / np.sqrt(self.nt2)
            self.Rtwosided_fft = Rtwosided_fft[..., :nfmax]
        else:
            self.Rtwosided_fft = R
        # bring frequency to first dimension
        self.Rtwosided_fft = self.Rtwosided_fft.transpose(2, 0, 1)

        if self.isava is None:
            self.Iop = Identity(self.nr * self.nt2)
        else:
            self.Iop = Restriction(self.nr * self.nt2, isava,
                                   dims=(self.nt2, self.nr), dir=1)
        if S is not None:
            self.Sop = BlockDiag([S, S])        



    def apply_multiplepoints(self, f1_inv_minus,f1_inv_plus, nvsx, usematmul=False):

        nvs = nvsx
        

        
        Rop = MDC(self.Rtwosided_fft, self.nt2, nv=nvs,
                  dt=self.dt, dr=self.dr, twosided=False,
                  conj=False, transpose=False, prescaled=self.prescaled,
                  usematmul=usematmul, dtype=self.dtype)
        R1op = MDC(self.Rtwosided_fft, self.nt2, nv=nvs,
                   dt=self.dt, dr=self.dr, twosided=False,
                   conj=True, transpose=False, prescaled=self.prescaled,
                   usematmul=usematmul, dtype=self.dtype)
        
        Iop = Identity(self.nr * nvs * self.nt2)
        Gop = Block([[Iop, -1 * Rop],
                     [-1 * R1op, Iop]])

        f1_inv_minus = np.fft.fftshift(f1_inv_minus, axes=-1)
        f1_inv_plus = np.fft.fftshift(f1_inv_plus, axes=-1)
        
        f1_inv_tot = np.ones((2*self.nt2,self.nr,nvs))
        f1_inv_tot[:self.nt2] = f1_inv_minus.transpose(2, 1, 0)
        f1_inv_tot[self.nt2:] = f1_inv_plus.transpose(2, 0, 1)    

        
        
        g_inv = Gop * f1_inv_tot.ravel()
        g_inv = g_inv.reshape(2 * self.nt2, self.ns, nvs)
        g_inv_minus = -g_inv[: self.nt2].transpose(1, 2, 0)
        g_inv_plus = np.flip(g_inv[self.nt2 :], axis=0).transpose(1, 2, 0)

        g_inv_minus = np.fft.ifftshift(g_inv_minus, axes=-1)
        g_inv_plus  = np.fft.ifftshift(g_inv_plus, axes=-1)

        
        return g_inv_minus, g_inv_plus

