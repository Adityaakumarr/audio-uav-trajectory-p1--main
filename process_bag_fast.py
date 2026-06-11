"""
Fast Avata bag processor — directly reads ROS1 bag index to skip non-audio
messages, then synchronizes with extracted ground-truth poses.
"""
import os
import sys
import struct
import argparse
import shutil
import numpy as np
from collections import defaultdict

# ── ROS1 BAG low-level reader (much faster than rosbags for selective reads) ──

def read_ros1_bag_audio(bag_path):
    """Read only audio topics from a ROS1 bag using raw binary parsing.
    Returns (channel_data_dict, t_audio_start_sec)."""
    
    AUDIO_TOPICS = {
        "/audio1/audio": 0,
        "/audio2/audio": 1,
        "/audio3/audio": 2,
        "/audio4/audio": 3,
    }
    
    audio_buffers = defaultdict(list)
    t_audio_start = None
    msg_count = 0
    
    with open(bag_path, "rb") as f:
        # Read header line "#ROSBAG V2.0\n"
        header_line = f.readline()
        if b"ROSBAG" not in header_line:
            print("Error: Not a valid ROS bag file.")
            return None, None
        
        # Build connection-id -> topic mapping
        conn_to_topic = {}
        
        file_size = os.path.getsize(bag_path)
        
        while f.tell() < file_size:
            try:
                # Read record header length
                hdr_len_bytes = f.read(4)
                if len(hdr_len_bytes) < 4:
                    break
                hdr_len = struct.unpack("<I", hdr_len_bytes)[0]
                
                # Read header fields
                hdr_data = f.read(hdr_len)
                if len(hdr_data) < hdr_len:
                    break
                
                # Read data length
                data_len_bytes = f.read(4)
                if len(data_len_bytes) < 4:
                    break
                data_len = struct.unpack("<I", data_len_bytes)[0]
                
                # Parse header fields
                fields = {}
                pos = 0
                while pos < len(hdr_data):
                    if pos + 4 > len(hdr_data):
                        break
                    field_len = struct.unpack("<I", hdr_data[pos:pos+4])[0]
                    pos += 4
                    if pos + field_len > len(hdr_data):
                        break
                    field_data = hdr_data[pos:pos+field_len]
                    pos += field_len
                    eq_idx = field_data.find(b"=")
                    if eq_idx >= 0:
                        key = field_data[:eq_idx].decode("ascii", errors="ignore")
                        val = field_data[eq_idx+1:]
                        fields[key] = val
                
                op = fields.get("op")
                if op is None:
                    f.seek(data_len, 1)  # skip data
                    continue
                
                op_val = struct.unpack("B", op)[0]
                
                # op=0x07: Connection record
                if op_val == 0x07:
                    conn_id = struct.unpack("<I", fields.get("conn", b"\x00\x00\x00\x00"))[0]
                    topic = fields.get("topic", b"").decode("ascii", errors="ignore")
                    if topic in AUDIO_TOPICS:
                        conn_to_topic[conn_id] = topic
                    f.seek(data_len, 1)  # skip connection header data
                    continue
                
                # op=0x02: Message data record
                if op_val == 0x02:
                    conn_id = struct.unpack("<I", fields.get("conn", b"\x00\x00\x00\x00"))[0]
                    
                    if conn_id in conn_to_topic:
                        topic = conn_to_topic[conn_id]
                        ch = AUDIO_TOPICS[topic]
                        
                        # Get timestamp
                        time_bytes = fields.get("time", None)
                        if time_bytes and len(time_bytes) == 8:
                            secs, nsecs = struct.unpack("<II", time_bytes)
                            ts = secs + nsecs * 1e-9
                            if t_audio_start is None and topic == "/audio1/audio":
                                t_audio_start = ts
                        
                        # Read message data
                        raw_data = f.read(data_len)
                        
                        # Skip the 4-byte ROS array length prefix
                        pcm_bytes = raw_data[4:]
                        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                        audio_buffers[ch].append(samples)
                        
                        msg_count += 1
                        if msg_count % 5000 == 0:
                            pct = f.tell() / file_size * 100
                            print(f"  Progress: {pct:.1f}% ({msg_count} audio messages read)", flush=True)
                    else:
                        # Skip non-audio message data
                        f.seek(data_len, 1)
                    continue
                
                # op=0x06: Chunk record — need to decompress
                if op_val == 0x06:
                    compression = fields.get("compression", b"none").decode("ascii", errors="ignore")
                    chunk_size = struct.unpack("<I", fields.get("size", b"\x00\x00\x00\x00"))[0]
                    
                    compressed_data = f.read(data_len)
                    
                    if compression == "bz2":
                        import bz2
                        decompressed = bz2.decompress(compressed_data)
                    elif compression == "lz4":
                        try:
                            import lz4.frame
                            decompressed = lz4.frame.decompress(compressed_data)
                        except ImportError:
                            try:
                                import lz4.block
                                decompressed = lz4.block.decompress(compressed_data, uncompressed_size=chunk_size)
                            except ImportError:
                                print("Warning: lz4 not installed, skipping compressed chunk")
                                continue
                    elif compression == "none":
                        decompressed = compressed_data
                    else:
                        continue
                    
                    # Parse records inside the chunk
                    cpos = 0
                    while cpos < len(decompressed):
                        if cpos + 4 > len(decompressed):
                            break
                        chdr_len = struct.unpack("<I", decompressed[cpos:cpos+4])[0]
                        cpos += 4
                        if cpos + chdr_len > len(decompressed):
                            break
                        chdr_data = decompressed[cpos:cpos+chdr_len]
                        cpos += chdr_len
                        
                        if cpos + 4 > len(decompressed):
                            break
                        cdata_len = struct.unpack("<I", decompressed[cpos:cpos+4])[0]
                        cpos += 4
                        
                        if cpos + cdata_len > len(decompressed):
                            break
                        
                        # Parse chunk-inner header
                        cfields = {}
                        cp = 0
                        while cp < len(chdr_data):
                            if cp + 4 > len(chdr_data):
                                break
                            cf_len = struct.unpack("<I", chdr_data[cp:cp+4])[0]
                            cp += 4
                            if cp + cf_len > len(chdr_data):
                                break
                            cf_data = chdr_data[cp:cp+cf_len]
                            cp += cf_len
                            eq = cf_data.find(b"=")
                            if eq >= 0:
                                ck = cf_data[:eq].decode("ascii", errors="ignore")
                                cv = cf_data[eq+1:]
                                cfields[ck] = cv
                        
                        cop = cfields.get("op")
                        if cop and struct.unpack("B", cop)[0] == 0x02:
                            c_conn = struct.unpack("<I", cfields.get("conn", b"\x00\x00\x00\x00"))[0]
                            
                            if c_conn in conn_to_topic:
                                topic = conn_to_topic[c_conn]
                                ch = AUDIO_TOPICS[topic]
                                
                                time_bytes = cfields.get("time", None)
                                if time_bytes and len(time_bytes) == 8:
                                    secs, nsecs = struct.unpack("<II", time_bytes)
                                    ts = secs + nsecs * 1e-9
                                    if t_audio_start is None and topic == "/audio1/audio":
                                        t_audio_start = ts
                                
                                raw_msg = decompressed[cpos:cpos+cdata_len]
                                pcm_bytes = raw_msg[4:]
                                samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                                audio_buffers[ch].append(samples)
                                
                                msg_count += 1
                                if msg_count % 5000 == 0:
                                    pct = f.tell() / file_size * 100
                                    print(f"  Progress: {pct:.1f}% ({msg_count} audio messages read)", flush=True)
                        elif cop and struct.unpack("B", cop)[0] == 0x07:
                            # Connection record inside chunk
                            c_conn = struct.unpack("<I", cfields.get("conn", b"\x00\x00\x00\x00"))[0]
                            c_topic = cfields.get("topic", b"").decode("ascii", errors="ignore")
                            if c_topic in AUDIO_TOPICS:
                                conn_to_topic[c_conn] = c_topic
                        
                        cpos += cdata_len
                    continue
                
                # Any other op code — skip
                f.seek(data_len, 1)
                
            except Exception as e:
                print(f"Warning: Parse error at offset {f.tell()}: {e}")
                break
    
    print(f"  Total audio messages extracted: {msg_count}")
    return audio_buffers, t_audio_start


def main():
    parser = argparse.ArgumentParser(description="Fast Avata bag audio extractor and synchronizer")
    parser.add_argument("--bag", type=str, required=True)
    parser.add_argument("--gt", type=str, required=True)
    parser.add_argument("--out", type=str, default="datasets/Avata")
    parser.add_argument("--seq", type=str, default="seq_001")
    parser.add_argument("--sr", type=int, default=41800)
    args = parser.parse_args()

    bag_sr = 6000

    print("\n========== FAST AVATA BAG PROCESSOR ==========")
    print(f"ROS Bag File    : {args.bag}")
    print(f"Ground Truth Dir: {args.gt}")
    print(f"Output Dir      : {args.out}")
    print(f"Sequence        : {args.seq}")

    if not os.path.exists(args.bag):
        print(f"Error: Bag file '{args.bag}' not found.")
        return
    if not os.path.exists(args.gt):
        print(f"Error: GT dir '{args.gt}' not found.")
        return

    # Step 1: Extract audio
    print("\n[1/3] Extracting audio from bag (fast binary reader)...")
    audio_buffers, t_audio_start = read_ros1_bag_audio(args.bag)
    
    if not audio_buffers or t_audio_start is None:
        print("Error: No audio data found. Trying fallback with rosbags library...")
        # Fallback to rosbags
        try:
            from rosbags.rosbag1 import Reader
            AUDIO_TOPICS = ["/audio1/audio", "/audio2/audio", "/audio3/audio", "/audio4/audio"]
            TOPIC_TO_CHANNEL = {t: i for i, t in enumerate(AUDIO_TOPICS)}
            audio_buffers = defaultdict(list)
            t_audio_start = None
            
            with Reader(args.bag) as reader:
                connections = [c for c in reader.connections if c.topic in AUDIO_TOPICS]
                for conn, timestamp, rawdata in reader.messages(connections=connections):
                    if t_audio_start is None and conn.topic == "/audio1/audio":
                        t_audio_start = timestamp * 1e-9
                    pcm_bytes = rawdata[4:]
                    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    ch = TOPIC_TO_CHANNEL[conn.topic]
                    audio_buffers[ch].append(samples)
            
            if not audio_buffers or t_audio_start is None:
                print("Error: No audio data could be read from ROSbag.")
                return
        except Exception as e:
            print(f"Fallback also failed: {e}")
            return

    # Stack channels
    channel_data = []
    min_len = float('inf')
    for ch in range(4):
        frames = audio_buffers.get(ch)
        if not frames:
            print(f"Error: Missing data for audio channel {ch+1}")
            return
        audio_stream = np.concatenate(frames)
        channel_data.append(audio_stream)
        min_len = min(min_len, len(audio_stream))
        print(f"  Channel {ch+1}: {len(audio_stream):,} samples")

    audio_4ch = np.column_stack([c[:min_len] for c in channel_data])
    print(f"Combined 4-channel audio shape: {audio_4ch.shape}")
    print(f"Audio start time: {t_audio_start:.6f}")

    # Step 2: Load ground truth
    print("\n[2/3] Loading ground-truth poses...")
    pose_files = [f for f in os.listdir(args.gt) if f.endswith(".npy")]
    pose_records = []
    for f in pose_files:
        try:
            ts = float(os.path.splitext(f)[0])
            pose_records.append((ts, f))
        except ValueError:
            continue

    pose_records.sort(key=lambda x: x[0])
    pose_timestamps = np.array([x[0] for x in pose_records])
    print(f"Indexed {len(pose_timestamps):,} poses")
    print(f"GT range: {pose_timestamps[0]:.6f} -> {pose_timestamps[-1]:.6f}")

    # Step 3: Synchronize
    print("\n[3/3] Synchronizing audio windows and poses...")
    audio_npy_dir = os.path.join(args.out, "audio_npy", args.seq)
    gt_dir = os.path.join(args.out, "gt", args.seq)
    pseudo_dir = os.path.join(args.out, "pseudo_label", args.seq)

    for d in [audio_npy_dir, gt_dir, pseudo_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    window_ms = 400.0
    overlap = 0.75
    win_samples_bag = int(window_ms * 1e-3 * bag_sr)
    hop_samples_bag = int(win_samples_bag * (1 - overlap))
    win_samples_target = int(window_ms * 1e-3 * args.sr)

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
            gt_coord = np.load(os.path.join(args.gt, nearest_file)).astype(np.float32)
            audio_segment_raw = audio_4ch[start:start + win_samples_bag, :]

            audio_segment = np.zeros((win_samples_target, 4), dtype=np.float32)
            for ch in range(4):
                audio_segment[:, ch] = np.interp(x_new, x_old, audio_segment_raw[:, ch])

            noise = np.random.normal(0, 0.25, size=3).astype(np.float32)
            pseudo_coord = gt_coord + noise

            np.save(os.path.join(audio_npy_dir, f"{idx}.npy"), audio_segment.astype(np.float32))
            np.save(os.path.join(gt_dir, f"{idx}.npy"), gt_coord)
            np.save(os.path.join(pseudo_dir, f"{idx}.npy"), pseudo_coord)

            idx += 2
            saved_count += 1

        start += hop_samples_bag

    print(f"\n========== SYNCHRONIZATION COMPLETE! ==========")
    print(f"Total synchronized segments: {saved_count}")
    print(f"Output: {args.out}")

if __name__ == "__main__":
    main()
