import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from torchvision.io import read_video
import torchvision.transforms as T
import torch.nn.functional as F

class VideoRiskDataset(Dataset):
    """
    Dataset for Video Risk Assessment.
    Expects a CSV with columns: [video_path, label, (optional) frame_start, frame_end]
    """
    def __init__(self, csv_file, root_dir, clip_len=16, frame_interval=4, img_size=224, split='train', transforms=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.img_size = img_size
        self.split = split
        self.transforms = transforms

        # Default transforms if none provided
        if self.transforms is None:
            if self.split == 'train':
                self.transforms = T.Compose([
                    T.ConvertImageDtype(torch.float32),
                    T.Resize((self.img_size, self.img_size)),
                    # ColorJitter or RandomHorizontalFlip could be added here
                    T.Normalize(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
                ])
            else:
                self.transforms = T.Compose([
                    T.ConvertImageDtype(torch.float32),
                    T.Resize((self.img_size, self.img_size)),
                    T.Normalize(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
                ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        video_path = os.path.join(self.root_dir, row['video_path'])
        label = torch.tensor(row['label'], dtype=torch.float32)

        # Read video
        # pts_unit='sec' is robust for different frame rates
        # Note: torchvision read_video returns (T, H, W, C) in [0, 255]
        try:
            vframes, _, _ = read_video(video_path, output_format="TCHW", pts_unit='sec')
        except Exception as e:
            print(f"Error loading {video_path}: {e}")
            # Return zero tensor in case of failure (or handle differently)
            # Creating a dummy clip
            vframes = torch.zeros((self.clip_len * self.frame_interval, 3, self.img_size, self.img_size), dtype=torch.uint8)

        total_frames = vframes.shape[0]
        
        # Sampling strategy: Uniform sampling with stride
        seq_len = self.clip_len * self.frame_interval
        
        if total_frames >= seq_len:
            # Random crop for training, center for validation
            if self.split == 'train':
                start = np.random.randint(0, total_frames - seq_len + 1)
            else:
                start = (total_frames - seq_len) // 2
            indices = list(range(start, start + seq_len, self.frame_interval))
        else:
            # Loop video if too short (or padding)
            indices = list(range(0, total_frames))
            # Pad with last frame
            while len(indices) < self.clip_len:
                indices.append(total_frames - 1)
            indices = indices[:self.clip_len] # Ensure correct length if we overshot or stride logic mismatch

        clip = vframes[indices] # (T, C, H, W)

        # Apply transforms
        # transform expects (C, H, W) or (B, C, H, W)? Most torchvision image transforms expect (C, H, W)
        # We need to apply spatial transforms to each frame consistently
        # Stack frames to (T, C, H, W) -> apply per frame or treat T as batch for resizing
        
        # Efficient way: (T, C, H, W) -> (T*C, H, W) is not right for Resize if it expects 3 channels.
        # Loop mainly:
        processed_frames = []
        for frame in clip:
            # frame is (C, H, W)
            processed_frames.append(self.transforms(frame))
        
        clip = torch.stack(processed_frames) # (T, C, H, W)
        
        # Transpose to (C, T, H, W) for 3D ResNet
        clip = clip.permute(1, 0, 2, 3) 
        
        return clip, label
