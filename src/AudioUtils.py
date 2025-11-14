import librosa
import numpy as np

# Load audio using librosa
def load_audio(path, sr=16000):
    audio, _ = librosa.load(path, sr=sr)
    return audio, sr

# Simple Voice Activity Detection (energy-based)
def simple_vad(audio, sr=16000, frame_ms=30, thresh=0.01):
    frame_len = int(sr * frame_ms / 1000)
    segments = []
    start = None

    for i in range(0, len(audio), frame_len):
        frame = audio[i:i+frame_len]
        energy = np.sum(frame ** 2)

        # start of speech
        if energy > thresh and start is None:
            start = i / sr

        # end of speech
        elif energy < thresh and start is not None:
            end = i / sr
            segments.append((start, end))
            start = None

    # If audio ends while speaking
    if start is not None:
        segments.append((start, len(audio) / sr))

    return segments

# Extract portion of audio
def cut(audio, sr, start, end):
    return audio[int(start*sr):int(end*sr)]
