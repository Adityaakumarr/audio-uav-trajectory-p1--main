import os
import json
import torch
import numpy as np
from tqdm import tqdm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from dataloader.dataloader_tutorial import UAVLoader
from network.audio_net import AudioNet

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_temporal_key(line):
    try:
        parts = line.replace("\\", "/").split("/")
        # Find seq_XXX and frame number (.npy file)
        seq_part = None
        frame_part = None
        for p in parts:
            if 'seq_' in p:
                seq_part = p
            if p.endswith('.npy'):
                frame_part = p
        
        seq_num = int(seq_part.split("_")[1]) if seq_part and "_" in seq_part else 0
        file_idx = int(os.path.splitext(frame_part)[0]) if frame_part else 0
        return (seq_num, file_idx)
    except Exception:
        return (0, 0)

def smooth_with_gp(predict_array):
    print("  Applying GP Smoothing...")
    kernel = C(1.0, (1e-3, 1e3)) * RBF(100.0, (1e-1, 1e4))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.1, n_restarts_optimizer=10, normalize_y=True)
    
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
    print(f"Evaluating on device: {device}")

    checkpoint_path = "output/checkpoints/gcc_combined_5drone.pth"
    val_anno_path = "dataset/val_anno.txt"

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    if not os.path.exists(val_anno_path):
        print(f"Error: Annotation not found at {val_anno_path}")
        return

    # Load validation lines
    with open(val_anno_path, "r", encoding="utf-8") as f:
        val_lines = [line.strip() for line in f.readlines() if line.strip()]

    # Group lines by drone
    drones = ["Pham4", "Mavic2", "Mavic3", "M300", "Avata"]
    drone_lines = {d: [] for d in drones}
    for line in val_lines:
        matched = False
        for d in drones:
            if d in line:
                drone_lines[d].append(line)
                matched = True
                break
        if not matched:
            print(f"Warning: Line could not be grouped to any drone: {line}")

    # Load model
    state_dict = torch.load(checkpoint_path, map_location=device)
    in_channels = state_dict['convt1.weight'].shape[1]
    kernel_num = state_dict['convt1.weight'].shape[0]
    print(f"Loaded checkpoint with in_channels={in_channels}, kernel_num={kernel_num}")

    model = AudioNet(kerel_num=kernel_num, in_channels=in_channels).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # Target stats normalization params
    mean = np.array([2.370453, 7.071116, 9.55415], dtype=np.float32)
    std = np.array([2.0044913, 5.648387, 5.4611444], dtype=np.float32)

    results = {}

    for d in drones:
        lines = drone_lines[d]
        if not lines:
            print(f"No validation lines found for drone: {d}")
            continue

        # Sort temporally for sequence smoothing
        lines.sort(key=get_temporal_key)
        print(f"\nEvaluating {d} with {len(lines)} validation samples...")

        gt_list = []
        pred_list = []

        for name in tqdm(lines, desc=f"  Inference ({d})"):
            # Clean name to get relative paths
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

            if 'Mavic2' in name:
                audio_root = 'datasets/Mavic2/audio_npy'
                gt_root = 'datasets/Mavic2/gt'
            elif 'Mavic3' in name:
                audio_root = 'datasets/Mavic3/audio_npy'
                gt_root = 'datasets/Mavic3/gt'
            elif 'Avata' in name:
                audio_root = 'datasets/Avata/audio_npy'
                gt_root = 'datasets/Avata/gt'
            elif 'M300' in name:
                audio_root = 'datasets/M300/audio_npy'
                gt_root = 'datasets/M300/gt'
            elif 'Pham4' in name:
                audio_root = 'datasets/Pham4/audio_npy'
                gt_root = 'datasets/Pham4/gt'
            else:
                print(f"Error: Unknown drone name in line: {name}")
                continue

            audio_name = os.path.join(audio_root, base_name + '_gcc6ch.npy')
            gt_name = os.path.join(gt_root, base_name + '.npy')

            if not os.path.exists(audio_name) or not os.path.exists(gt_name):
                # Fallback to no suffix just in case
                audio_name_alt = os.path.join(audio_root, base_name + '.npy')
                if os.path.exists(audio_name_alt):
                    # We might need to compute feature on the fly or load it, but dataloader uses gcc6ch
                    pass
                print(f"Warning: file not found: {audio_name} or {gt_name}")
                continue

            spec = np.load(audio_name)
            gt = np.load(gt_name) # physical meters

            spec_tensor = torch.from_numpy(spec).float().unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(spec_tensor).cpu().numpy()[0]

            # Unscale prediction
            pred_physical = pred * std + mean

            gt_list.append(gt)
            pred_list.append(pred_physical)

        if len(gt_list) == 0:
            print(f"Warning: No valid samples evaluated for drone: {d}")
            continue

        gt_array = np.array(gt_list)
        pred_array = np.array(pred_list)

        # Calculate Raw metrics
        Dx_raw, Dy_raw, Dz_raw, E_raw = calculate_metrics(gt_array, pred_array)

        # Calculate GP smoothed metrics
        smoothed_array = smooth_with_gp(pred_array)
        Dx_s, Dy_s, Dz_s, E_s = calculate_metrics(gt_array, smoothed_array)

        results[d] = {
            "raw": {"Dx": float(Dx_raw), "Dy": float(Dy_raw), "Dz": float(Dz_raw), "APE": float(E_raw)},
            "smoothed": {"Dx": float(Dx_s), "Dy": float(Dy_s), "Dz": float(Dz_s), "APE": float(E_s)}
        }

        print(f"Results for {d}:")
        print(f"  Raw:      Dx={Dx_raw:.4f} | Dy={Dy_raw:.4f} | Dz={Dz_raw:.4f} | APE={E_raw:.4f}")
        print(f"  Smoothed: Dx={Dx_s:.4f} | Dy={Dy_s:.4f} | Dz={Dz_s:.4f} | APE={E_s:.4f}")

    # Print a nice summary table
    print("\n" + "="*80)
    print("                  FINAL 5-DRONE EVALUATION RESULTS SUMMARY")
    print("="*80)
    print(f"{'Drone':<10} | {'Raw APE (m)':<15} | {'Smoothed APE (m)':<18} | {'Dx (Smooth)':<10} | {'Dy (Smooth)':<10} | {'Dz (Smooth)':<10}")
    print("-"*80)
    for d in drones:
        if d in results:
            r = results[d]["raw"]
            s = results[d]["smoothed"]
            print(f"{d:<10} | {r['APE']:<15.4f} | {s['APE']:<18.4f} | {s['Dx']:<10.4f} | {s['Dy']:<10.4f} | {s['Dz']:<10.4f}")
        else:
            print(f"{d:<10} | {'N/A':<15} | {'N/A':<18} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}")
    print("="*80)

    # Save results to a json file
    with open("output/checkpoints/gcc_combined_5drone_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print("Saved metrics to output/checkpoints/gcc_combined_5drone_metrics.json")

if __name__ == "__main__":
    main()
