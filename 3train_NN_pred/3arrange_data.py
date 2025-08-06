import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision 
import time

from skimage import io
from torch.utils.data import TensorDataset, DataLoader
from model import *
from train_mask import *

## help set all random seeds to a fixed value
def set_seed(seed):
    """Set all random seeds to a fixed value and take out any
    randomness from cuda kernels

    Parameters
    ----------
    seed : :obj:`int`
        Seed number

    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

    return True


## Let's begin by checking we have access to a GPU and tell Torch we would like to use it:
device = 'cpu'
if torch.cuda.device_count() > 0 and torch.cuda.is_available():
    print("Cuda installed! Running on GPU!")
    device = torch.device(torch.cuda.current_device())
    print(f'Device: {device} {torch.cuda.get_device_name(device)}')
else:
    print("No GPU available!")


## batch_size
batch_size=16


## input data
normalization_num=1																

nvsz = 38
nvsx = 108
nr =  201
nt =  1080
# choose training data, validation data and test data randomly
np.random.seed(10)
# proportion of each dataset
prop_training = 0.008
prop_validation = 0.002
prop_test = 0.99
# number of each dataset
num_training    = int(prop_training * nvsz * nvsx)
num_validation  = int(prop_validation * nvsz * nvsx)
num_test        = int(prop_test * nvsz * nvsx)
# Randomly choose the indices 
indices_all   = np.arange(nvsz * nvsx)
indices_training   = np.random.choice(indices_all, size=num_training, replace=False)
indices_remaining  = np.setdiff1d(indices_all, indices_training)
indices_validation = np.random.choice(indices_remaining, size=num_validation, replace=False)
indices_test       = np.setdiff1d(indices_remaining, indices_validation)

nt2 = nt*2-1
# Combine the training data and predicted data
predicted_data = np.zeros((nvsz*nvsx, 1, nr, nt2), dtype=np.float32)
training_out = np.load('../1_new/training_out.npy')
predicted_data[indices_training] = training_out
del training_out
validation_out = np.load('../1_new/validation_out.npy')
predicted_data[indices_validation] = validation_out
del validation_out
output_np = np.load('./output.npy')
predicted_data[indices_test] = output_np * normalization_num
del output_np

f1_inv_minus = predicted_data[:,0]
del predicted_data
f1_inv_minus = f1_inv_minus.reshape((nvsz,nvsx,nr,nt2))

# Save each matrix slice to separate files
for i in range(nvsz):
    print(i)
    slice_data = f1_inv_minus[i]
    np.save(f'data/f1_inv_minus_{i}.npy', slice_data)






