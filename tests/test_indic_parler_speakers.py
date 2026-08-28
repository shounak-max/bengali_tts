"""
Test harness script to evaluate IndicParler speaker voices and emotions side-by-side.
Generates audio files in `data/audio_cache/` for each named speaker and emotion token.
"""

import os
import sys

# Ensure root project directory is in PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.base_adapter import ModelConfig
from src.adapters.local_indic_parler import IndicParlerAdapter

TEST_TEXT = "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত।"

SPEAKER_PROMPTS = {
    "Aditi_Narration": "Aditi speaks in Bengali with Narration emotion, calm and clear, at a moderate pace. High quality audio, no noise.",
    "Riya_Happy": "Riya speaks in Bengali with Happy emotion, warm and uplifting, at a moderate pace. High quality audio, no noise.",
    "Rashmi_Sad": "Rashmi speaks in Bengali with Sad emotion, soft and slow delivery. High quality audio, no background noise.",
    "Tapan_News": "Tapan speaks in Bengali with News emotion, authoritative and professional, at a moderate pace. High quality studio recording.",
    "Arjun_Narration": "Arjun speaks in Bengali with Narration emotion, expressive and dynamic delivery. High quality audio with no background noise.",
    "Arnav_Surprise": "Arnav speaks in Bengali with Surprise emotion, fast-paced and high energy. High quality recording with no noise.",
    "Sita_Conversational": "Sita speaks in Bengali with Conversation emotion, natural and relaxed, warm tone. High quality recording.",
}


def run_speaker_grid_test():
    config = ModelConfig(
        id="indic_parler_bengali",
        name="IndicParler-TTS Bengali",
        type="local",
        provider="ai4bharat",
        adapter_class="IndicParlerAdapter",
        checkpoint="ai4bharat/indic-parler-tts",
        device="cpu"
    )

    print("Initializing IndicParlerAdapter...")
    adapter = IndicParlerAdapter(config)
    is_avail, status = adapter.check_availability()
    print(f"Availability Status: {status}")

    if not is_avail:
        print("IndicParler adapter is not available. Check dependencies.")
        return

    output_dir = os.path.join("data", "audio_cache")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n--- Running IndicParler Speaker & Emotion Grid Test ({len(SPEAKER_PROMPTS)} prompts) ---")
    print(f"Prompt Text: {TEST_TEXT}\n")

    for key, desc in SPEAKER_PROMPTS.items():
        print(f"Synthesizing [{key}]...")
        print(f"  Caption: \"{desc}\"")
        res = adapter.synthesize(TEST_TEXT, description=desc, temperature=1.0)

        if res.success:
            file_name = f"indicparler_test_{key}.wav"
            file_path = os.path.join(output_dir, file_name)
            with open(file_path, "wb") as f:
                f.write(res.audio_bytes)
            print(f"  ✅ Saved -> {file_path} (Duration: {res.duration_seconds:.2f}s, Latency: {res.latency_seconds:.2f}s, RTF: {res.real_time_factor:.2f}x)\n")
        else:
            print(f"  ❌ Failed -> Error: {res.error_message}\n")

    print("Grid test finished!")


if __name__ == "__main__":
    run_speaker_grid_test()
