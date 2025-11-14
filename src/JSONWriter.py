import json
import os

# Save output data (dialogue + score) as JSON
def write_output_json(text, confidence, output_path="output.json"):
    data = {
        "transcribed_text": text,
        "confidence": confidence
    }

    # Write JSON file
    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)

    print(f"\n✔ Output saved to {output_path}")
