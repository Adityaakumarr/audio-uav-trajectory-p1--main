"""Extract Mavic3 ground truth coordinates from Mavic3.zip"""
import os
import zipfile
from tqdm import tqdm

def main():
    zip_path = "D:/Mavic3.zip"
    dest_dir = "datasets/Mavic3/ground_truth"
    
    if not os.path.exists(zip_path):
        print(f"Error: Zip file not found at {zip_path}.")
        return

    os.makedirs(dest_dir, exist_ok=True)
    print(f"Opening {zip_path}...")
    
    with zipfile.ZipFile(zip_path, "r") as z:
        gt_members = [m for m in z.infolist() if m.filename.startswith("Mavic3/ground_truth/") and m.filename.endswith(".npy")]
        print(f"Found {len(gt_members)} ground truth files to extract.")
        
        for member in tqdm(gt_members, desc="Extracting Ground Truth"):
            basename = os.path.basename(member.filename)
            if not basename:
                continue
            target_path = os.path.join(dest_dir, basename)
            with z.open(member) as source, open(target_path, "wb") as target:
                target.write(source.read())
                
    print(f"\nSuccessfully extracted {len(gt_members)} ground-truth coordinate files to: {dest_dir}")

if __name__ == "__main__":
    main()
