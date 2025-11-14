import whisper

# Load Whisper tiny model once (fastest)
model = whisper.load_model("tiny")

# Transcribe small audio segments
def transcribe_audio(wav):
    result = model.transcribe(wav, fp16=False)
    text = result.get("text", "")
    return text, 0.90  # fixed confidence for simplicity
