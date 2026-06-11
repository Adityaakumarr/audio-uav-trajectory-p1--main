import os
import numpy as np
import torch
import torchvision.transforms as T
from preprocess.audio_process import extract_gcc_phat_features

import argparse

def main():
    parser = argparse.ArgumentParser(description="Pre-compute and cache GCC-PHAT features.")
    parser.add_argument("--dir", type=str, default="dataset/audio_npy/seq_001/", help="Directory containing raw audio segments")
    args = parser.parse_args()

    audio_dir = args.dir
    if not os.path.exists(audio_dir):
        print(f"Error: Directory {audio_dir} does not exist.")
        return

    # 1. Walk and find all .npy files that do NOT end in _gcc6ch.npy
    files = [f for f in os.listdir(audio_dir) if f.endswith(".npy") and not f.endswith("_gcc6ch.npy")]
    files.sort()
    
    print(f"Found {len(files)} files to process.")
    
    # Resize with antialias=True (applies to spatial dimensions)
    resize_transform = T.Resize((224, 64), antialias=True)
    
    for idx, filename in enumerate(files):
        filepath = os.path.join(audio_dir, filename)
        
        # 2. Load the raw audio array of shape (samples, 4), transpose to (4, samples)
        audio = np.load(filepath).T
        
        # 3. Call extract_gcc_phat_features on it
        features = extract_gcc_phat_features(audio)
        
        # 4. Resize and Crop using torch tensor operations
        tensor = torch.from_numpy(features)
        tensor = resize_transform(tensor)
        tensor = tensor[:, :64, :64]
        
        # 5. Apply per-channel normalization on the cropped tensor
        for c in range(tensor.shape[0]):
            c_mean = tensor[c].mean()
            c_std = tensor[c].std()
            tensor[c] = (tensor[c] - c_mean) / (c_std + 1e-8)
            
        # 6. Save the result as a new .npy file with _gcc6ch appended before .npy
        out_features = tensor.numpy().astype(np.float32)
        out_filename = filename[:-4] + "_gcc6ch.npy"
        out_filepath = os.path.join(audio_dir, out_filename)
        np.save(out_filepath, out_features)
        
        # 7. Print progress every 100 files
        if (idx + 1) % 100 == 0 or (idx + 1) == len(files):
            print(f"Processed {idx + 1}/{len(files)} files.")

if __name__ == "__main__":
    main()
