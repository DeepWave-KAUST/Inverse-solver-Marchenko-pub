import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from sklearn.metrics import accuracy_score

def train(model, criterion, optimizer, batch_size, data_loader, device='cpu', plotflag= False):
    """Training step

    Perform a training step over the entire training data (1 epoch of training)

    Parameters
    ----------
    model : :obj:`torch.nn.Module`
        Model
    criterion : :obj:`torch.nn.modules.loss`
        Loss function
    optimizer : :obj:`torch.optim`
        Optimizer
    data_loader : :obj:`torch.utils.data.dataloader.DataLoader`
        Training dataloader
    device : :obj:`str`, optional
        Device

    Returns
    -------
    loss : :obj:`float`
        Loss over entire dataset

    """

    ws_training = np.load('../1_new/ws_training.npy')
    model.train()
    loss = 0
    i=-1    
    for X, y in data_loader:
        i= i+1
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        yprob = model(X)
        
        ws = ws_training[ i*batch_size:(i+1)*batch_size, :, :]
        ws = torch.from_numpy(ws).float()
        ws = ws.to(device)
        yprob[:,0] = yprob[:,0,:,:] * ws
    
        ls = criterion(yprob.reshape(-1), y.reshape(-1))  # Use reshape instead of view here as well       
        ls.backward()
        optimizer.step()
        loss += ls.item()
    loss /= len(data_loader)

    del X, y, ws, ws_training
    return loss


def evaluate(model, criterion, batch_size, data_loader, device='cpu', plotflag= False):
    """Evaluation step

    Perform an evaluation step over the entire training data

    Parameters
    ----------
    model : :obj:`torch.nn.Module`
        Model
    criterion : :obj:`torch.nn.modules.loss`
        Loss function
    data_loader : :obj:`torch.utils.data.dataloader.DataLoader`
        Evaluation dataloader
    device : :obj:`str`, optional
        Device

    Returns
    -------
    loss : :obj:`float`
        Loss over entire dataset

    """
    ws_validation = np.load('../1_new/ws_validation.npy')
    model.train()  # not eval because https://github.com/facebookresearch/SparseConvNet/issues/166
    #model.eval()
    loss = 0    
    i=-1    
    for X, y in data_loader:
        X, y = X.to(device), y.to(device)
        i= i+1 
        with torch.no_grad():
            yprob = model(X)
           
            ws = ws_validation[i*batch_size:(i+1)*batch_size, :, :]
            ws = torch.from_numpy(ws).float()
            ws = ws.to(device)
            yprob[:,0] = yprob[:,0,:,:] * ws

            ls = criterion(yprob.reshape(-1), y.reshape(-1))  # Use reshape instead of view here as well
        loss += ls.item()
    loss /= len(data_loader)
    
    del X, y, ws, ws_validation
    return loss

    
