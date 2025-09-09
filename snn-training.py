
import os 

import numpy as np 

from tqdm import tqdm

import torch
from torch.utils.data import DataLoader 
 
from event_dataset import CustomDataset 
from snn_model import RepNet_SNN 


def getPeriodicity(periodLength):
    periodicity = torch.nn.functional.threshold(periodLength, 2, 0) # THE 
    periodicity = -torch.nn.functional.threshold(-periodicity, -1, -1)
    return periodicity

import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    xs, ys = zip(*batch)  # assuming dataset returns (X, y)
    # pad X along time dimension (dim=0)
    xs = pad_sequence(xs, batch_first=True)  # shape: (batch, max_len, 128, 128)
    # print(ys, "length", len(ys))
    # print(ys.shape)
    # ys = torch.tensor(ys)
    return xs, ys


training_data = CustomDataset(
    "./event_csv/split_data/artificial/a*.csv",
    "./npy_file/artificial_data_real_count.npy",
    correction_on_length = True) 
print("trainin data amount", len(training_data))
train_dataloader = DataLoader(
    training_data, batch_size=64, shuffle=True,
    collate_fn=collate_fn)
print("dataset ", training_data[2])

lr = 0.001
frame_per_vid = 64
use_cuda = torch.cuda.is_available() 
device = torch.device("cuda" if use_cuda else "cpu")

model = RepNet_SNN(frame_per_vid)
model = model.to(device=device)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=lr )

lossMAE = torch.nn.SmoothL1Loss() 
lossBCE = torch.nn.BCEWithLogitsLoss() 

saveCkpt = True
ckpt_name = "rep_snn"
trainLosses = [] 

for epoch in tqdm(range(0, 5)):
    pbar = tqdm(train_dataloader, total=len(train_dataloader))
    mae = 0 
    mae_count = 0 
    fscore = 0 
    i = 1 
    a = 0 
    for X, y in pbar: 
        print(y)
        print(type(y), isinstance(y, torch.Tensor))
        if isinstance(y, (list, tuple)):
            print("length ", len(y))
            y = y[0]
        y = torch.as_tensor(y)

        torch.cuda.empty_cache() 
        model.train() 
        X = X.to(device).float() 
        y1 = y.to(device).float() 
        y2 = getPeriodicity(y1).to(device).float() 

        y1pred, y2pred = model(X)
        loss1 = lossMAE(y1pred, y1)
        loss2 = lossBCE(y2pred, y2)

        loss = loss1 + 5*loss2

        countpred = torch.sum((y2pred > 0) / (y1pred + 1e-1), 1)
        count = torch.sum((y2 > 0) / (y1 + 1e-1), 1)
        loss3 = torch.sum(torch.div(torch.abs(countpred - count), (count + 1e-1)))

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()
        train_loss = loss.item()
        trainLosses.append(train_loss)
        mae += loss1.item()
        mae_count += loss3.item()

        del X, y, y1, y2, y1pred, y2pred
        i+=1
        pbar.set_postfix({'Epoch': epoch,
                            'MAE_period': (mae/i),
                            'MAE_count' : (mae_count/i),
                            'Mean Tr Loss':np.mean(trainLosses[-i+1:])})

        #save checkpoint
        if saveCkpt:
            checkpoint = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'trainLosses' : trainLosses,
                # 'valLosses' : valLosses
            }
            try:
                torch.save(checkpoint,
                       'checkpoint/' + ckpt_name + str(epoch) + '.pt')
            except Exception as e : 
                try:
                    os.makedirs("checkpoint", exist_ok=True)
                    torch.save(checkpoint,
                       'checkpoint/' + ckpt_name + str(epoch) + '.pt')
                except Exception as er : 
                    print(f"tried resolving directory error encountered error: {er}")
                print(f"error saving checkpoint {e}")

print(trainLosses)