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
from train import *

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
normalization_num = 1
training_in = np.load('../1_new/training_in.npy') / normalization_num
training_out = np.load('../1_new/training_out.npy') / normalization_num
training_in = torch.from_numpy(training_in).float()
training_out = torch.from_numpy(training_out).float()


training_dataset = TensorDataset(training_in, training_out)
del training_in
training_loader  = DataLoader(training_dataset, batch_size=batch_size, shuffle=False) # False
del training_dataset

validation_in = np.load('../1_new/validation_in.npy') / normalization_num
validation_out = np.load('../1_new/validation_out.npy') / normalization_num
validation_in  = torch.from_numpy(validation_in).float()
validation_out = torch.from_numpy(validation_out).float()
validation_dataset = TensorDataset(validation_in, validation_out)
del validation_in
validation_loader  = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False) # False
del validation_dataset


## UNet Architecture
set_seed(15)
network = UNet(1, 1, hidden_channels=16, levels=5).to(device)
print(network)

num_params = sum(p.numel() for p in network.parameters())
print("Total number of parameters: ", num_params)


## Training
n_epochs = 200
lr = 0.001

criterion = nn.MSELoss()
optim = torch.optim.Adam(network.parameters(), lr=lr)
train_loss_history = np.zeros(n_epochs)
test_loss_history = np.zeros(n_epochs)

t0 = time.time()
for i in range(n_epochs):
    train_loss = train(network, criterion, optim, batch_size, 
                                       training_loader, device=device, 
                                       plotflag= False)
    test_loss = evaluate(network, criterion, batch_size, 
                                        validation_loader, device=device, 
                                        plotflag= False)
    train_loss_history[i] = train_loss
    test_loss_history[i] = test_loss
    print(f'Epoch {i}, Training Loss {train_loss:.6f}, Test Loss {test_loss:.6f}')
print('Elapsed time (mins): ', (time.time() - t0) / 60.)   

plt.figure()
plt.plot(train_loss_history[1:], 'k', label='Train')
plt.plot(test_loss_history[1:], 'r', label='Valid')
plt.title('Loss history')
plt.savefig("Loss.png")
plt.legend()

np.save('train_loss_history.npy',train_loss_history)
np.save('val_loss_history.npy',test_loss_history)

# save a model
torch.save(network.state_dict(), 'ft.pt')





