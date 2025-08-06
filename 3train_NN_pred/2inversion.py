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
    torch.backends.cudnn.deterministic = True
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


## UNet Architecture
set_seed(15)
network = UNet(1, 1, hidden_channels=16, levels=5)
network.load_state_dict(torch.load('ft.pt', map_location=device))
network.to(device)
network.train()
     
set_seed(15)    
for param in network.parameters():
    param.requires_grad = False
    
## batch_size
batch_size=16

## input data
normalization_num = 1    
    
## predict for test data
test_in = np.load('../1_new/test_in.npy')/ normalization_num
test_out = np.load('../1_new/test_out.npy') / normalization_num
test_in = torch.from_numpy(test_in).float()
test_out = torch.from_numpy(test_out).float()

test_vsz = np.load('../1_new/test_vsz.npy')
test_vsx = np.load('../1_new/test_vsx.npy')
test_vsz = torch.from_numpy(test_vsz).float()  # if you later embed it as an index
test_vsx = torch.from_numpy(test_vsx).float()  # if you later embed it as an index

test_dataset = TensorDataset(test_out, test_vsz, test_vsx)
del test_out
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) # False
del test_dataset


training_in = np.load('../1_new/training_in.npy')
training_vsz = np.load('../1_new/training_vsz.npy')
training_vsx = np.load('../1_new/training_vsx.npy')
validation_in = np.load('../1_new/validation_in.npy')
validation_vsz = np.load('../1_new/validation_vsz.npy')
validation_vsx = np.load('../1_new/validation_vsx.npy')

# Concatenate train and val data
all_in = np.concatenate([training_in, validation_in], axis=0)
all_vsz = np.concatenate([training_vsz, validation_vsz], axis=0)
all_vsx = np.concatenate([training_vsx, validation_vsx], axis=0)

all_in = torch.from_numpy(all_in / normalization_num).float()
all_vsz = torch.from_numpy(all_vsz).float()
all_vsx = torch.from_numpy(all_vsx).float()
all_coords = torch.stack([all_vsx, all_vsz], dim=1).to(device)  # Shape: (N_total, 2)

# Output tensor for recovered x
recovered_x = torch.zeros_like(test_in)

# Inversion settings
n_iter = 2
lr = 1e-1
loss_fn = torch.nn.MSELoss()
all_losses = []

available_coords = all_coords.clone()  # Start with training coords        
available_x = all_in.clone().to(device)  # <- ADD .to(device) here

remaining_indices = list(range(test_in.shape[0])) # Indices to process
processed_indices = []
test_coords = torch.stack([test_vsx, test_vsz], dim=1) # Shape: (N_test, 2)

def total_variation(x):
    # x: (B, 1, nr, nt2)
    diff_i = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])  # vertical (receiver) diff
    diff_j = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])  # horizontal (time) diff
    return diff_i.sum() + diff_j.sum()
    
tv_weight = 7e-9  # You can tune this

# Inversion part (modified)
t0 = time.time()
while remaining_indices:
    print(f"Remaining points: {len(remaining_indices)}")

    # Get coordinates of remaining test points
    batch_test_coords = test_coords[remaining_indices].to(device)  # (R, 2)

    # Compute distances to available coordinates
    dists = torch.cdist(batch_test_coords.unsqueeze(1), available_coords.unsqueeze(0))  # (R, 1, A)
    min_dists, closest_indices = torch.min(dists, dim=2)
    min_dists = min_dists.squeeze()
    closest_indices = closest_indices.squeeze()

    # Select batch_size_now closest points
    batch_size_now = min(batch_size, len(remaining_indices))
    sorted_indices = torch.argsort(min_dists)[:batch_size_now]
    batch_indices = [remaining_indices[i] for i in sorted_indices]

    # Distance check and warning
    distances_selected = min_dists[sorted_indices].cpu().numpy()
    print("Distances for this batch:", distances_selected)
    if np.any(distances_selected > 24):
        print("WARNING: Some distances exceed 24 meters!", distances_selected[distances_selected > 24])

    # Initial guess x with shifting
    x_init_list = []
    for idx, ci in enumerate(closest_indices[sorted_indices]):
        test_coord = batch_test_coords[sorted_indices[idx]].cpu().numpy()
        known_coord = available_coords[ci].cpu().numpy()

        initial_guess_before = available_x[ci,0].cpu().numpy()
        shift_matrix = initial_guess_before.copy()

        dvsx_diff = test_coord[0] - known_coord[0]
        dvsz_diff = known_coord[1] - test_coord[1]

        # Horizontal (vsx) shift
        if dvsx_diff == -15:
            shift_matrix = np.concatenate((initial_guess_before[1:], np.zeros((1, initial_guess_before.shape[-1]))), axis=-2)
        elif dvsx_diff == 15:
            shift_matrix = np.concatenate((np.zeros((1, initial_guess_before.shape[-1])), initial_guess_before[:-1]), axis=-2)

        # Lateral (vsz) shift
        if dvsz_diff == 24:
            shift_matrix = np.concatenate((np.zeros((initial_guess_before.shape[-2], 4)), initial_guess_before[:, :-4]), axis=-1)
        elif dvsz_diff == -24:
            shift_matrix = np.concatenate((initial_guess_before[:, 4:], np.zeros((initial_guess_before.shape[-2], 4))), axis=-1)

        x_init_list.append(torch.tensor(shift_matrix).float())

    x_init = torch.stack(x_init_list).unsqueeze(1).to(device).detach().requires_grad_()

    # Target data for this batch
    b_target_batch = test_in[batch_indices].to(device)
    batch_coords = test_coords[batch_indices].to(device)

    optimizer = torch.optim.Adam([x_init], lr=lr)
    batch_losses = []

    for j in range(n_iter):
        optimizer.zero_grad()
        b_pred = network(x_init)  # Forward pass

        data_loss = loss_fn(b_pred, b_target_batch)
        tv_loss = total_variation(x_init)
        l1_loss = torch.abs(x_init).sum()
        
        # loss = data_loss + tv_weight * tv_loss
        loss = data_loss + tv_weight * l1_loss
        
        batch_losses.append(loss.item())
        loss.backward()
        optimizer.step()

    all_losses.append(batch_losses)

    # Save optimized x
    recovered_x[batch_indices] = x_init.detach().cpu()

    # Update available pool
    available_coords = torch.cat([available_coords, batch_coords], dim=0)
    available_x = torch.cat([available_x, x_init.detach()], dim=0)

    # Remove processed indices
    for i in sorted(sorted_indices.tolist(), reverse=True):
        del remaining_indices[i]

print('Inverse retrieval time (mins):', (time.time() - t0) / 60.)

output_np = recovered_x.cpu().numpy()
np.save('output.npy',output_np)
del recovered_x
del network
test_in = test_in.numpy() if torch.is_tensor(test_in) else test_in

all_losses_np = np.array(all_losses)
# Compute mean loss over all batches per iteration
mean_loss_per_iter = all_losses_np.mean(axis=0)

# Plot loss for the first batch as an example
plt.figure(figsize=(8, 5))
plt.plot(mean_loss_per_iter, marker='o')
plt.title("Mean Loss per Iteration")
plt.xlabel("Iteration")
plt.ylabel("MSE Loss")
plt.grid(True)
plt.savefig("MSE_Loss_pred2_l1.png")

np.save("loss_history_inversion.npy", np.array(all_losses))





