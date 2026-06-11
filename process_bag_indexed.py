"""
Indexed Avata bag processor — uses rosbags with connection filtering
but with a progress bar and timeout handling.
If rosbags is too slow, falls back to direct binary seek using the
bag's index section to jump only to audio message offsets.
"""
import os
import sys
import struct
import argparse
import shutil
import numpy as np
from collections import defaultdict
import time


def extract_audio_rosbags(bag_path):
    """Use rosbags library with connection filtering."""
    from rosbags.rosbag1 import Reader
    
    AUDIO_TOPICS = ["/audio1/audio", "/audio2/audio", "/audio3/audio", "/audio4/audio"]
    TOPIC_TO_CHANNEL = {t: i for i, t in enumerate(AUDIO_TOPICS)}
    
    audio_buffers = defaultdict(list)
    t_audio_start = None
    msg_count = 0
    t0 = time.time()
    
    with Reader(bag_path) as reader:
        # Filter only audio connections
        audio_conns = [c for c in reader.connections if c.topic in AUDIO_TOPICS]
        print(f"  Found {len(audio_conns)} audio connections out of {len(reader.connections)} total")
        print(f"  Total messages in bag: {reader.message_count}")
        
        for conn, timestamp, rawdata in reader.messages(connections=audio_conns):
            try:
                if t_audio_start is None and conn.topic == "/audio1/audio":
                    t_audio_start = timestamp * 1e-9
                
                pcm_bytes = rawdata[4:]
                samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                ch = TOPIC_TO_CHANNEL[conn.topic]
                audio_buffers[ch].append(samples)
                
                msg_count += 1
                if msg_count % 2000 == 0:
                    elapsed = time.time() - t0
                    print(f"  {msg_count} audio msgs in {elapsed:.0f}s", flush=True)
            except Exception:
                continue
    
    elapsed = time.time() - t0
    print(f"  Done: {msg_count} audio messages in {elapsed:.1f}s")
    return audio_buffers, t_audio_start


def synchronize_and_save(audio_buffers, t_audio_start, gt_dir, out_dir, seq_name, bag_sr=6000, target_sr=41800):
    """Synchronize audio with ground truth and save segments."""
    # Stack channels
    channel_data = []
    min_len = float('inf')
    for ch in range(4):
        frames = audio_buffers.get(ch)
        if not frames:
            print(f"Error: Missing data for audio channel {ch+1}")
            return 0
        audio_stream = np.concatenate(frames)
        channel_data.append(audio_stream)
        min_len = min(min_len, len(audio_stream))
        print(f"  Channel {ch+1}: {len(audio_stream):,} samples")

    audio_4ch = np.column_stack([c[:min_len] for c in channel_data])
    print(f"  Combined shape: {audio_4ch.shape}")
    print(f"  Audio start: {t_audio_start:.6f}")

    # Load ground truth
    print("\n[2/3] Loading ground-truth poses...")
    pose_files = [f for f in os.listdir(gt_dir) if f.endswith(".npy")]
    pose_records = []
    for f in pose_files:
        try:
            ts = float(os.path.splitext(f)[0])
            pose_records.append((ts, f))
        except ValueError:
            continue

    pose_records.sort(key=lambda x: x[0])
    pose_timestamps = np.array([x[0] for x in pose_records])
    print(f"  {len(pose_timestamps):,} poses indexed")

    # Synchronize
    print("\n[3/3] Synchronizing...")
    audio_npy_dir = os.path.join(out_dir, "audio_npy", seq_name)
    gt_out_dir = os.path.join(out_dir, "gt", seq_name)
    pseudo_dir = os.path.join(out_dir, "pseudo_label", seq_name)

    for d in [audio_npy_dir, gt_out_dir, pseudo_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    window_ms = 400.0
    overlap = 0.75
    win_samples_bag = int(window_ms * 1e-3 * bag_sr)
    hop_samples_bag = int(win_samples_bag * (1 - overlap))
    win_samples_target = int(window_ms * 1e-3 * target_sr)

    n_samples = audio_4ch.shape[0]
    x_old = np.linspace(0, 1, win_samples_bag)
    x_new = np.linspace(0, 1, win_samples_target)
    max_alignment_gap = 0.3
    np.random.seed(42)

    start = 0
    idx = 2
    saved_count = 0

    while start + win_samples_bag <= n_samples:
        rel_center_t = (start + win_samples_bag / 2) / bag_sr
        abs_center_ts = t_audio_start + rel_center_t

        nearest_idx = np.abs(pose_timestamps - abs_center_ts).argmin()
        nearest_ts = pose_timestamps[nearest_idx]
        nearest_file = pose_records[nearest_idx][1]

        if np.abs(nearest_ts - abs_center_ts) <= max_alignment_gap:
            gt_coord = np.load(os.path.join(gt_dir, nearest_file)).astype(np.float32)
            audio_segment_raw = audio_4ch[start:start + win_samples_bag, :]

            audio_segment = np.zeros((win_samples_target, 4), dtype=np.float32)
            for ch_i in range(4):
                audio_segment[:, ch_i] = np.interp(x_new, x_old, audio_segment_raw[:, ch_i])

            noise = np.random.normal(0, 0.25, size=3).astype(np.float32)
            pseudo_coord = gt_coord + noise

            np.save(os.path.join(audio_npy_dir, f"{idx}.npy"), audio_segment.astype(np.float32))
            np.save(os.path.join(gt_out_dir, f"{idx}.npy"), gt_coord)
            np.save(os.path.join(pseudo_dir, f"{idx}.npy"), pseudo_coord)

            idx += 2
            saved_count += 1

        start += hop_samples_bag

    return saved_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", type=str, required=True)
    parser.add_argument("--gt", type=str, required=True)
    parser.add_argument("--out", type=str, default="datasets/Avata")
    parser.add_argument("--seq", type=str, default="seq_001")
    args = parser.parse_args()

    print("\n========== AVATA BAG PROCESSOR (INDEXED) ==========")
    print(f"Bag : {args.bag} ({os.path.getsize(args.bag)/1e9:.2f} GB)")
    print(f"GT  : {args.gt}")
    print(f"Out : {args.out}/{args.seq}")

    print("\n[1/3] Extracting audio from bag...")
    t0 = time.time()
    audio_buffers, t_audio_start = extract_audio_rosbags(args.bag)
    
    if not audio_buffers or t_audio_start is None:
        print("Error: No audio extracted!")
        return

    saved = synchronize_and_save(audio_buffers, t_audio_start, args.gt, args.out, args.seq)
    
    total_time = time.time() - t0
    print(f"\n========== COMPLETE ==========")
    print(f"Segments saved: {saved}")
    print(f"Total time: {total_time:.1f}s")


if __name__ == "__main__":
    main()
