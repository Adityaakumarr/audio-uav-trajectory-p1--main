import os

for split in ['train_anno', 'val_anno']:
    # Phantom 4: prefix the untagged split
    pham4_lines = open(f'datasets/Pham4/{split}.txt', 'r', encoding='utf-8').readlines()
    pham4_tagged = [f'Pham4/audio_npy/{l.strip()}\n' for l in pham4_lines]

    # Mavic 2: read the tagged split directly
    mavic2_tagged = open(f'datasets/Mavic2/{split}_tagged.txt', 'r', encoding='utf-8').readlines()

    # Avata FPV: read the tagged split directly
    avata_tagged = open(f'datasets/Avata/{split}_tagged.txt', 'r', encoding='utf-8').readlines()

    combined = pham4_tagged + mavic2_tagged + avata_tagged

    # Ensure output directory exists
    os.makedirs('dataset', exist_ok=True)
    
    with open(f'dataset/{split}.txt', 'w', encoding='utf-8') as f:
        f.writelines(combined)

    print(f'{split}: {len(combined)} total samples (Pham4: {len(pham4_tagged)}, Mavic2: {len(mavic2_tagged)}, Avata: {len(avata_tagged)})')
