import torch
from torch.utils.data import Dataset
import torch.nn as nn
import os
import glob
import librosa
import numpy as np

class MIMIIDataset(Dataset):
    def __init__(self, data_path="data"):
        self.data_path = data_path
        self.data = []
        self.labels = []
        self.collect_data()
        self.embedding_model = EmbeddingModel(11)
        
    def collect_data(self):
        machine_types = ['fan', 'pump', 'slider', 'valve']
        
        for machine_idx, machine in enumerate(machine_types):
            machine_path = os.path.join(self.data_path, machine)
            if os.path.exists(machine_path):
                for section in os.listdir(machine_path):
                    section_path = os.path.join(machine_path, section)
                    
                    normal_path = os.path.join(section_path, "normal")
                    if os.path.exists(normal_path):
                        for wav_file in glob.glob(os.path.join(normal_path, "*.wav"))[:100]:
                            mfcc = self.extract_mfcc(wav_file)
                            if mfcc is not None:
                                self.data.append((mfcc, machine_idx, 0))
                    
                    abnormal_path = os.path.join(section_path, "abnormal")
                    if os.path.exists(abnormal_path):
                        for wav_file in glob.glob(os.path.join(abnormal_path, "*.wav"))[:100]:
                            mfcc = self.extract_mfcc(wav_file)
                            if mfcc is not None:
                                self.data.append((mfcc, machine_idx, 1))
    
    def extract_mfcc(self, file_path):
        try:
            y, sr = librosa.load(file_path, sr=16000)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
            return mfcc
        except:
            return None
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        mfcc_feature = self.data[index][0]
        device_num = self.data[index][1]
        label = self.data[index][2]
        
        mfcc_feature_tensor = torch.from_numpy(mfcc_feature).float()
        device_num_tensor = torch.tensor(device_num).long()
        device_num_embedding = self.embedding_model(device_num_tensor)
        
        return mfcc_feature_tensor, device_num_embedding, label

class EmbeddingModel(nn.Module):
    def __init__(self, num_devices):
        super(EmbeddingModel, self).__init__()
        self.device_num = nn.Embedding(num_devices, 11)
    
    def forward(self, device_num_tensor):
        return self.device_num(device_num_tensor)
