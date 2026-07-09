import os
import torch
import random
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import logging
import json

from v2 import config as cfg

logger = logging.getLogger(__name__)

class PreparedLatentDataset(Dataset):
    """
    Map-style dataset that reads pre-filtered, uncompressed .pt tubelets from a disk buffer.
    Provides TRUE IID sampling by globally shuffling the filename list.
    Bypasses PyArrow overhead, allowing for massive PyTorch NUM_WORKERS and high throughput.
    """
    def __init__(self, buffer_dir: str, split: str = "train", seed: int = 42):
        super().__init__()
        self.buffer_dir = Path(buffer_dir)
        self.split = split
        self.seed = seed
        
        if not self.buffer_dir.exists():
            raise RuntimeError(f"Buffer directory {self.buffer_dir} does not exist! Run buffer_worker.py first.")
            
        # Get all .pt files
        self.files = [f for f in os.listdir(self.buffer_dir) if f.endswith('.pt')]
        
        if len(self.files) == 0:
            logger.warning(f"Warning: Buffer {self.buffer_dir} is empty.")
            
        # Global Shuffle to guarantee true IID randomness
        rng = random.Random(self.seed)
        rng.shuffle(self.files)
        
        # We don't do a split filter here, because the entire dataset is effectively just for training right now.
        # But if validation is requested, we can take a small slice.
        if split == "val":
            # Just take the first 100 for validation logic if needed
            self.files = self.files[:100]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.buffer_dir / self.files[idx]
        # Lightning fast read of pure uncompressed torch tensor
        z = torch.load(file_path, weights_only=True)
        return z

def get_dataloaders(buffer_dir: str, batch_size: int = 64, num_workers: int = 16, seed: int = 42):
    """
    Constructs the train dataloader pointing to the specified active buffer.
    """
    train_ds = PreparedLatentDataset(buffer_dir, split="train", seed=seed)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        num_workers=num_workers,
        prefetch_factor=cfg.PREFETCH_FACTOR if num_workers > 0 else None,
        pin_memory=True,
        shuffle=True # Redundant but safe
    )
    
    # We return train_loader, train_loader (since val is not heavily used in this phase of SSL)
    # The trainer logic only expects a tuple of (train, val).
    return train_loader, train_loader
