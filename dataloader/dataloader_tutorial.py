import os
import numpy as np
import numpy.random as rng
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data.dataset import Dataset
from preprocess.audio_process import *
from preprocess.image_process import *

np.random.seed(42)

class UAVLoader(Dataset):
    def __init__(self, annotation_lines,root_path,dark_aug=0,testing=0):  
        super(UAVLoader, self).__init__()
        self.annotation_lines   = annotation_lines
        self.audio_path         = os.path.join(root_path,'audio_npy')
        self.gt_path            = os.path.join(root_path,'gt')
        self.pseudo_label_path       = os.path.join(root_path,'pseudo_label')

    def __len__(self):
        return len(self.annotation_lines)

    def __getitem__(self, index):
        name = self.annotation_lines[index].strip()
        
        # Strip off the prefix if it's there to avoid path duplication
        clean_name = name
        if name.startswith('Pham4/audio_npy/'):
            clean_name = name[len('Pham4/audio_npy/'):]
        elif name.startswith('Mavic2/audio_npy/'):
            clean_name = name[len('Mavic2/audio_npy/'):]
        elif name.startswith('Avata/audio_npy/'):
            clean_name = name[len('Avata/audio_npy/'):]
        elif name.startswith('Mavic3/audio_npy/'):
            clean_name = name[len('Mavic3/audio_npy/'):]
        elif name.startswith('M300/audio_npy/'):
            clean_name = name[len('M300/audio_npy/'):]
            
        base_name, _ = os.path.splitext(clean_name)

        # Detect drone from path
        if 'Mavic2' in name:
            audio_root = 'datasets/Mavic2/audio_npy'
            gt_root = 'datasets/Mavic2/gt'
            pseudo_root = 'datasets/Mavic2/pseudo_label'
        elif 'Mavic3' in name:
            audio_root = 'datasets/Mavic3/audio_npy'
            gt_root = 'datasets/Mavic3/gt'
            pseudo_root = 'datasets/Mavic3/pseudo_label'
        elif 'Avata' in name:
            audio_root = 'datasets/Avata/audio_npy'
            gt_root = 'datasets/Avata/gt'
            pseudo_root = 'datasets/Avata/pseudo_label'
        elif 'M300' in name:
            audio_root = 'datasets/M300/audio_npy'
            gt_root = 'datasets/M300/gt'
            pseudo_root = 'datasets/M300/pseudo_label'
        elif 'Pham4' in name:
            audio_root = 'datasets/Pham4/audio_npy'
            gt_root = 'datasets/Pham4/gt'
            pseudo_root = 'datasets/Pham4/pseudo_label'
        else:
            audio_root = self.audio_path
            gt_root = self.gt_path
            pseudo_root = self.pseudo_label_path

        audio_name = os.path.join(audio_root, base_name + '_gcc6ch.npy')
        gt_name = os.path.join(gt_root, base_name + '.npy')
        pseudo_label_name = os.path.join(pseudo_root, base_name + '.npy')
        
        # Load pre-computed 6-channel features directly to speed up training
        spec = np.load(audio_name)
        spec = torch.from_numpy(spec).float()

        gt = np.load(gt_name)
        pseudo_label = np.load(pseudo_label_name)

        # Standard Scale Target Normalization for high-stability regression convergence
        mean = np.array([2.370453, 7.071116, 9.55415], dtype=np.float32)
        std = np.array([2.0044913, 5.648387, 5.4611444], dtype=np.float32)

        gt = (gt - mean) / std
        pseudo_label = (pseudo_label - mean) / std

        gt = torch.from_numpy(gt).float()
        pseudo_label = torch.from_numpy(pseudo_label).float()

        return spec, gt, pseudo_label

