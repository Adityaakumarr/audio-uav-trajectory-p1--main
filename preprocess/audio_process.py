import os
import numpy as np
import librosa

def compute_gcc_phat(sig1, sig2, n_fft=512):
    # Compute librosa.stft on both signals with n_fft=512, hop_length=128, window='hann'
    S1 = librosa.stft(sig1, n_fft=n_fft, hop_length=128, window='hann')
    S2 = librosa.stft(sig2, n_fft=n_fft, hop_length=128, window='hann')
    
    # Compute cross-power spectrum as S1 multiplied by complex conjugate of S2
    cross_power = S1 * np.conj(S2)
    
    # Divide by absolute value plus 1e-8
    gcc_phat = cross_power / (np.abs(cross_power) + 1e-8)
    
    # Return real part as float32 array shape (F, T)
    return np.real(gcc_phat).astype(np.float32)

def extract_gcc_phat_features(audio_4ch, sr=48000, n_fft=512, hop_length=128):
    # Apply existing global min-max normalization first
    audio_min = audio_4ch.min()
    audio_max = audio_4ch.max()
    if audio_max > audio_min:
        audio_4ch = (audio_4ch - audio_min) / (audio_max - audio_min)
        
    # Compute log-magnitude STFT for each of 4 channels as log(abs(stft) + 1e-8)
    log_mags = []
    for i in range(4):
        stft_chan = librosa.stft(audio_4ch[i], n_fft=n_fft, hop_length=hop_length, window='hann')
        log_mag = np.log(np.abs(stft_chan) + 1e-8)
        log_mags.append(log_mag)
        
    # Compute GCC-PHAT for mic pairs (0,1) and (2,3)
    gcc_01 = compute_gcc_phat(audio_4ch[0], audio_4ch[1], n_fft=n_fft)
    gcc_23 = compute_gcc_phat(audio_4ch[2], audio_4ch[3], n_fft=n_fft)
    
    # Stack all 6 arrays to shape (6, F, T)
    features = np.stack(log_mags + [gcc_01, gcc_23], axis=0).astype(np.float32)
    
    return features

def make_seq_audio(audio_path, name):
    name = name.replace("\\", "/")
    parts = name.split("/")
    index = parts[-1][:-4]
    past_audio = np.load(os.path.join(audio_path, name))
    for f in range(1, 5):
        file_name = f"{parts[0]}/{int(index)-2*f}.npy"
        current_pos = np.load(os.path.join(audio_path, file_name))
        past_audio = np.concatenate((past_audio, current_pos), 0)
    return past_audio
