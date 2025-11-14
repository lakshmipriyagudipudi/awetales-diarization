import librosa
import numpy as np

# Extract MFCC mean embedding for speaker identity
def extract_embed(wav, sr):
    mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=25)
    return np.mean(mfcc, axis=1)

# Cosine similarity between two embeddings
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Decide whether segment matches target speaker
def is_target(target_emb, seg_emb, threshold=0.65):
    score = cosine(target_emb, seg_emb)
    return score > threshold, score
