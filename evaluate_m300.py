import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from tqdm import tqdm
import torchvision.transforms as T_trans

from dataloader.dataloader_tutorial import UAVLoader
from network.audio_net import AudioNet
from preprocess.audio_process import extract_gcc_phat_features

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def evaluate_model(model, val_lines, audio_path, gt_path, device):
    model.eval()
    gt_list = []
    predict_list = []
    
    print("\nRunning model inference on M300 validation samples...")
    for name in tqdm(val_lines, desc="  Evaluating", unit="sample"):
        base_name, _ = os.path.splitext(name)
        audio_file = os.path.join(audio_path, base_name + '_gcc6ch.npy')
        gt_file = os.path.join(gt_path, base_name + '.npy')
        
        try:
            # Load pre-cached 6-channel features directly
            features = np.load(audio_file)
            tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)
            
            with torch.no_grad():
                pred = model(tensor)
                pred = pred.cpu().detach().numpy()[0]
                
                # Inverse Standard Scale Target Normalization
                mean = np.array([2.370453, 7.071116, 9.55415], dtype=np.float32)
                std = np.array([2.0044913, 5.648387, 5.4611444], dtype=np.float32)
                pred = pred * std + mean
                
                predict_list.append(pred)
                
            gt = np.load(gt_file)
            gt_list.append(gt)
        except Exception as e:
            print(f"Warning: Skipping file {name} due to loading error: {e}")
            continue
            
    return np.array(gt_list), np.array(predict_list)

def smooth_with_gp(predict_array):
    print("Applying Gaussian Process Smoothing...")
    kernel = C(1.0, (1e-3, 1e3)) * RBF(100.0, (1e-1, 1e4))
    # Using n_restarts_optimizer=0 for fast and responsive plotting
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.1, n_restarts_optimizer=0, normalize_y=True)
    
    X = np.arange(len(predict_array)).reshape(-1, 1)
    smoothed = []
    for col in range(3):
        y = predict_array[:, col]
        gp.fit(X, y)
        y_smoothed = gp.predict(X)
        smoothed.append(y_smoothed)
        
    return np.column_stack(smoothed)

def calculate_metrics(gt, pred):
    Dx = np.mean(np.abs(gt[:, 0] - pred[:, 0]))
    Dy = np.mean(np.abs(gt[:, 1] - pred[:, 1]))
    Dz = np.mean(np.abs(gt[:, 2] - pred[:, 2]))
    E = np.mean(np.sqrt(np.sum((gt - pred) ** 2, axis=1)))
    return Dx, Dy, Dz, E

def main():
    set_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    checkpoint = "output/checkpoints/gcc_specialized_M300.pth"
    root_dir = "datasets/M300"
    
    # Load validation frames
    seq_dir = os.path.join(root_dir, "audio_npy", "seq_001")
    val_lines = sorted(
        [os.path.join("seq_001", f) for f in os.listdir(seq_dir) if f.endswith(".npy") and not f.endswith("_gcc6ch.npy")],
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )
    
    print(f"Loaded {len(val_lines)} continuous sequence frames for M300.")
    
    # Load model checkpoint
    state_dict = torch.load(checkpoint, map_location=device)
    in_channels = state_dict['convt1.weight'].shape[1]
    kernel_num = state_dict['convt1.weight'].shape[0]
    
    model = AudioNet(kerel_num=kernel_num, in_channels=in_channels).to(device)
    model.load_state_dict(state_dict)
    
    audio_path = os.path.join(root_dir, "audio_npy")
    gt_path = os.path.join(root_dir, "gt")
    
    gt_array, predict_array = evaluate_model(model, val_lines, audio_path, gt_path, device)
    
    # Apply GP smoothing
    smoothed_array = smooth_with_gp(predict_array)
    
    # Calculate metrics
    Dx_raw, Dy_raw, Dz_raw, E_raw = calculate_metrics(gt_array, predict_array)
    Dx_s, Dy_s, Dz_s, E_s = calculate_metrics(gt_array, smoothed_array)
    
    print("\n" + "=" * 50)
    print("             M300 RAW MODEL PREDICTIONS             ")
    print("=" * 50)
    print(f"  Mean Error X (Dx)      : {Dx_raw:.4f} meters")
    print(f"  Mean Error Y (Dy)      : {Dy_raw:.4f} meters")
    print(f"  Mean Error Z (Dz)      : {Dz_raw:.4f} meters")
    print(f"  Average Position Error (E) : {E_raw:.4f} meters")
    print("=" * 50)
    
    print("\n" + "=" * 50)
    print("         M300 GAUSSIAN PROCESS SMOOTHED TRAJECTORY        ")
    print("=" * 50)
    print(f"  Mean Error X (Dx)      : {Dx_s:.4f} meters (Diff: {Dx_s-Dx_raw:+.4f})")
    print(f"  Mean Error Y (Dy)      : {Dy_s:.4f} meters (Diff: {Dy_s-Dy_raw:+.4f})")
    print(f"  Mean Error Z (Dz)      : {Dz_s:.4f} meters (Diff: {Dz_s-Dz_raw:+.4f})")
    print(f"  Average Position Error (E) : {E_s:.4f} meters (Diff: {E_s-E_raw:+.4f})")
    print("=" * 50)
    
    # Output directories
    out_dirs = [
        "output/checkpoints_m300",
        r"C:\Users\User\.gemini\antigravity-ide\brain\892fd3cc-fbaa-4a4a-bd95-c1c52fe3d04e"
    ]
    for od in out_dirs:
        os.makedirs(od, exist_ok=True)
        
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # --- Plot 1: 3D Trajectory ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(gt_array[:, 0], gt_array[:, 1], gt_array[:, 2], 'g--', label='Ground Truth (Leica)', linewidth=2)
    ax.scatter(predict_array[:, 0], predict_array[:, 1], predict_array[:, 2], c='blue', marker='o', alpha=0.3, label='Raw Predictions', s=12)
    ax.plot(smoothed_array[:, 0], smoothed_array[:, 1], smoothed_array[:, 2], 'r-', label='GP Smoothed Path', linewidth=2.5)
    
    ax.set_xlabel('X coordinate (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Y coordinate (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_zlabel('Z coordinate (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('M300 Matrix: 3D Trajectory Tracking', fontsize=15, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(True)
    
    for od in out_dirs:
        plt.savefig(os.path.join(od, "m300_trajectory_3d.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # --- Plot 2: 2D XY Projection ---
    plt.figure(figsize=(10, 8))
    plt.plot(gt_array[:, 0], gt_array[:, 1], 'g--', label='Ground Truth (Leica)', linewidth=2)
    plt.plot(predict_array[:, 0], predict_array[:, 1], 'b.', alpha=0.4, label='Raw Predictions', markersize=6)
    plt.plot(smoothed_array[:, 0], smoothed_array[:, 1], 'r-', label='GP Smoothed Path', linewidth=2.5)
    
    textstr = '\n'.join((
        r'$\mathbf{Error\ Distribution}$',
        r'$\mathrm{Mean\ APE}: %.4f\mathrm{\ m}$' % (E_s, ),
        r'$\mathrm{Std\ Dev}: %.4f\mathrm{\ m}$' % (np.std(np.sqrt(np.sum((gt_array - smoothed_array) ** 2, axis=1))), )))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
                 verticalalignment='top', bbox=props)
                 
    plt.xlabel('X coordinate (m)', fontsize=12, fontweight='bold')
    plt.ylabel('Y coordinate (m)', fontsize=12, fontweight='bold')
    plt.title('M300 Matrix: Top-Down (X-Y Plane) Projection', fontsize=15, fontweight='bold', pad=15)
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True)
    
    for od in out_dirs:
        plt.savefig(os.path.join(od, "m300_trajectory_2d_xy.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # --- Plot 3: Altitude vs Time ---
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(len(gt_array))
    plt.plot(time_steps, gt_array[:, 2], 'g--', label='Ground Truth (Leica)', linewidth=2)
    plt.plot(time_steps, predict_array[:, 2], 'b.', alpha=0.4, label='Raw Predictions', markersize=5)
    plt.plot(time_steps, smoothed_array[:, 2], 'r-', label='GP Smoothed Path', linewidth=2.5)
    
    plt.xlabel('Time Step (Index)', fontsize=12, fontweight='bold')
    plt.ylabel('Altitude / Z coordinate (m)', fontsize=12, fontweight='bold')
    plt.title('M300 Matrix: Altitude (Z-axis) Tracking over Time', fontsize=15, fontweight='bold', pad=15)
    plt.legend(fontsize=11)
    plt.grid(True)
    
    for od in out_dirs:
        plt.savefig(os.path.join(od, "m300_trajectory_altitude.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save metrics JSON
    metrics_data = {
        "raw_predictions": {
            "Dx": float(Dx_raw),
            "Dy": float(Dy_raw),
            "Dz": float(Dz_raw),
            "E": float(E_raw)
        },
        "gp_smoothed": {
            "Dx": float(Dx_s),
            "Dy": float(Dy_s),
            "Dz": float(Dz_s),
            "E": float(E_s)
        }
    }
    with open(os.path.join(out_dirs[0], "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4)
        
    print("M300 trajectory plots and metrics successfully generated!")

if __name__ == "__main__":
    main()
