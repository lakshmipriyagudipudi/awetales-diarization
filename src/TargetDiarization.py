from AudioUtils import load_audio, simple_vad, cut
from SpeakerUtils import extract_embed, is_target
from ASRModule import transcribe_audio

# This function performs:
# 1. Load mixture + target reference
# 2. Simple VAD segmentation
# 3. Speaker similarity check
# 4. ASR transcription
# 5. Return diarization list
def process_audio(mixture_path, target_path):

    print("\nLoading audio files...")
    mix, sr = load_audio(mixture_path)
    target_wav, _ = load_audio(target_path)

    print("Extracting target speaker embedding...")
    target_emb = extract_embed(target_wav, sr)

    print("Running basic VAD...")
    segments = simple_vad(mix, sr)

    diarization = []

    print("Processing segments...")
    for (start, end) in segments:
        seg_audio = cut(mix, sr, start, end)
        seg_emb = extract_embed(seg_audio, sr)

        # Check if this segment matches the target speaker
        is_tgt, score = is_target(target_emb, seg_emb)

        label = "Target" if is_tgt else "Other"

        # Run ASR on this segment
        text, conf = transcribe_audio(seg_audio)

        diarization.append({
            "speaker": label,
            "start": float(start),
            "end": float(end),
            "text": text.strip(),
            "confidence": round(conf, 2)
        })

    return diarization
