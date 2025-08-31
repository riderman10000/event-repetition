import os
import glob
import numpy as np  
import pandas as pd

import torch 
from torch.utils.data import Dataset, DataLoader

import event_tools.tools as tl 
import event_tools.e2v as e2v  


class CustomDataset(Dataset):
    def __init__(self, files, labels_path, 
                 device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                 width = 128, height = 128, decay = 0.9):        
        
        self.files = sorted(glob.glob(files)) 
        self.labels = np.load(labels_path)
        assert len(self.files) == len(self.labels), "length of the file mistake" 
        
        self.device = device 
        self.width = width 
        self.height = height 
        self.decay = decay 

# nature_real_count = np.load('./npy_file/nature_data_real_count.npy')

    def get_frames(self, file_path):
        events = tl.load_event_data(file_path)
        events_tensor = torch.tensor(events, dtype=torch.float32, device=self.device)
        
        # frames = e2v.get_event_frames_vectorized_mod(
        #     events_tensor, width=self.width, height=self.height, 
        #     decay=self.decay)
        
        print('type ', type(events_tensor[0][0]))
        print('data ', events_tensor[0][0])
        frames = e2v.get_event_frames_dynamic(
            events_tensor, 
            max_events_per_bin= 1000
        )
    
        return frames 
         
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        
        frames = self.get_frames(self.files[idx])
        label = self.labels[idx]
        
        return frames, label 
    
    def info(self, idx):
        print(f"files name : {self.files[idx]}, count : {self.labels[idx]}")

if __name__ == "__main__":    
    training_data = CustomDataset(
        "./event_csv/split_data/artificial/*.csv",
        "./npy_file/artificial_data_real_count.npy") 
    train_dataloader = DataLoader(
        training_data, batch_size=64, shuffle=True)
    
    print("train")