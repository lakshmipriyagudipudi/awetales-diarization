import os
import json
from TargetDiarization import process_audio

def ensure_out_folder():
    if not os.path.exists("out"):
        os.makedirs("out")

def save_json(data, path="out/diarization.json"):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"\n✔ diarization.json saved to {path}")

def main():
    print("Running AweTales Target Speaker Diarization Task...\n")

    mixture = "data/mixture_audio.wav"
    target = "data/target_sample.wav"

    # Validate input files
    if not os.path.exists(mixture):
        print("❌ mixture_audio.wav not found in data/")
        return

    if not os.path.exists(target):
        print("❌ target_sample.wav not found in data/")
        return

    print("✔ Input files found")
    ensure_out_folder()

    print("\nProcessing audio...")
    diar = process_audio(mixture, target)

    print("\nSaving JSON output...")
    save_json(diar)

    print("\n🎉 DONE! Check the 'out' folder for results.")

if __name__ == "__main__":
    main()
