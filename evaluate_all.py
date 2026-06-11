import os
import json
import subprocess
import sys

def main():
    checkpoints = [
        ("model_best.pth", "output/model_best.pth"),
        ("ablation_mel_Pham4.pth", "output/checkpoints/ablation_mel_Pham4.pth"),
        ("ablation_logmag_Pham4.pth", "output/checkpoints/ablation_logmag_Pham4.pth"),
        ("ablation_gcc_Pham4.pth", "output/checkpoints/ablation_gcc_Pham4.pth"),
        ("combined_alpha05.pth", "output/checkpoints/combined_alpha05.pth"),
        ("combined_alpha10.pth", "output/checkpoints/combined_alpha10.pth"),
        ("combined_alpha10_improved.pth", "output/checkpoints/combined_alpha10_improved.pth"),
    ]

    results = {}

    for name, path in checkpoints:
        print(f"\n========================================\nEvaluating {name}...\n========================================")
        if not os.path.exists(path):
            print(f"Skipping {name} (path {path} not found)")
            continue
            
        cmd = [sys.executable, "evaluate.py", "--checkpoint", path]
        subprocess.run(cmd, check=True)
        
        # Read metrics.json
        metrics_path = "output/metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                m = json.load(f)
                gp = m.get("gp_smoothed", m.get("raw_predictions"))
                results[name] = {
                    "Dx": gp["Dx"],
                    "Dy": gp["Dy"],
                    "Dz": gp["Dz"],
                    "APE": gp["E"]
                }
                print(f"Results for {name}:")
                print(f"  Dx: {gp['Dx']:.4f} | Dy: {gp['Dy']:.4f} | Dz: {gp['Dz']:.4f} | APE: {gp['E']:.4f}")

    # Print final table
    print("\n" + "="*50)
    print("=== REAL RESULTS ONLY ===")
    print("Checkpoint | Drone Evaluated | Dx | Dy | Dz | APE (GP)")
    for name, res in results.items():
        print(f"{name} | Pham4 | {res['Dx']:.4f} | {res['Dy']:.4f} | {res['Dz']:.4f} | {res['APE']:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
