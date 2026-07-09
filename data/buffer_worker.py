import os
import sys
import uuid
import json
import torch
import random
import logging
import argparse
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from v2 import config as cfg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def process_parquet_file(args):
    """
    Worker function to process a single parquet file.
    Extracts all valid tubelets and saves them as .pt files.
    """
    filename, target_dir, epsilon, tau_kinetic = args
    
    local_dir = "/root/v2/data/data/train"
    target_path = os.path.join(local_dir, filename)
    
    if not os.path.exists(target_path):
        return 0
        
    extracted_count = 0
    
    try:
        pf = pq.ParquetFile(target_path, memory_map=False)
        for batch in pf.iter_batches(batch_size=32):
            d = batch.to_pydict()
            for j in range(len(d['latent_bytes'])):
                latent_bytes = d['latent_bytes'][j]
                
                # Decompress
                z_np = np.frombuffer(latent_bytes, dtype=np.float32).copy().reshape(32, 24, 24, 768)
                z = torch.from_numpy(z_np)
                
                # Temporal Persistence Filter
                z_diff = torch.abs(z[1:] - z[:-1])
                z_diff_l1 = z_diff.mean(dim=(1, 2, 3))
                psi = torch.sum(torch.clamp(z_diff_l1 - epsilon, min=0.0)).item()
                
                if psi < tau_kinetic:
                    continue 
                    
                z = z.permute(3, 0, 1, 2)
                
                # Save as independent .pt file atomically
                out_path = os.path.join(target_dir, f"{uuid.uuid4().hex}.pt")
                tmp_path = out_path + ".tmp"
                torch.save(z, tmp_path)
                os.rename(tmp_path, out_path)
                extracted_count += 1
                
    except Exception as e:
        logger.error(f"Failed to process {filename}: {e}")
        
    return extracted_count

def fill_buffer(target_dir: str, num_workers: int = 12):
    """Fills the target buffer with random tubelets."""
    os.makedirs(target_dir, exist_ok=True)
    
    # Check current count in case of resume
    existing_files = [f for f in os.listdir(target_dir) if f.endswith('.pt')]
    current_count = len(existing_files)
    
    if current_count >= cfg.TUBELETS_PER_BUFFER:
        logger.info(f"Buffer {target_dir} is already full ({current_count}).")
        return
        
    logger.info(f"Filling {target_dir}. Current count: {current_count}/{cfg.TUBELETS_PER_BUFFER}")
    
    # Load calibration parameters
    calibration_path = cfg.CALIBRATION_OUTPUT_DIR / "calibration.json"
    if not calibration_path.exists():
        raise RuntimeError("calibration.json not found! Run calibration first.")
        
    with open(calibration_path, "r") as f:
        calib_data = json.load(f)
        epsilon = calib_data["epsilon_noise_floor"]
        tau_kinetic = calib_data["tau_kinetic_gate"]
        
    # Get local files
    local_dir = "/root/v2/data/data/train"
    all_files = [f for f in os.listdir(local_dir) if f.endswith('.parquet')]
    
    # Shuffle files to ensure global randomness
    random.shuffle(all_files)
    
    target_needed = cfg.TUBELETS_PER_BUFFER - current_count
    total_extracted = 0
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit tasks in chunks so we don't enqueue 150k files
        chunk_size = num_workers * 2
        file_idx = 0
        
        while total_extracted < target_needed and file_idx < len(all_files):
            tasks = []
            for _ in range(chunk_size):
                if file_idx < len(all_files):
                    tasks.append((all_files[file_idx], target_dir, epsilon, tau_kinetic))
                    file_idx += 1
                    
            futures = [executor.submit(process_parquet_file, task) for task in tasks]
            
            for future in as_completed(futures):
                total_extracted += future.result()
                
            logger.info(f"Progress: {current_count + total_extracted}/{cfg.TUBELETS_PER_BUFFER}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer", type=str, required=True, help="Target buffer path (e.g., /root/v2/data/buffer_A)")
    parser.add_argument("--workers", type=int, default=12, help="Number of PyArrow multiprocessing workers")
    args = parser.parse_args()
    
    fill_buffer(args.buffer, args.workers)
