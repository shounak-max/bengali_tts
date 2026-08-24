"""
Mock Synthetic Bengali TTS Adapter for zero-latency benchmarking and offline unit testing.
Generates modulated multi-tone waveform mimicking speech duration.
"""

import time
import numpy as np
from typing import Tuple
from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor


class MockTTSAdapter(TTSAdapter):
    """Adapter producing synthetic benchmark audio with zero network or GPU dependencies."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.sr = config.sample_rate or 22050

    def check_availability(self) -> Tuple[bool, str]:
        return True, "Mock Synthetic Benchmark Ready"

    def synthesize(self, text: str, **params) -> AudioResult:
        """Generate modulated synthetic tone based on text length."""
        start_time = time.perf_counter()
        cleaned_text = TextProcessor.normalize(text)
        char_count = len(cleaned_text)

        if not cleaned_text:
            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                success=False,
                error_message="Text is empty."
            )

        # Approximate speech duration: ~12-15 characters per second in Bengali
        duration = max(0.5, round(char_count / 14.0, 2))
        t = np.linspace(0, duration, int(self.sr * duration), endpoint=False)
        
        # Modulated harmonic tone to mimic vocal pitch variation
        f0 = 220.0  # Fundamental frequency A3
        pitch_mod = 1.0 + 0.1 * np.sin(2 * np.pi * 3 * t)
        tone = 0.3 * np.sin(2 * np.pi * f0 * pitch_mod * t) + \
               0.15 * np.sin(2 * np.pi * 2 * f0 * pitch_mod * t) + \
               0.08 * np.sin(2 * np.pi * 3 * f0 * pitch_mod * t)

        # Envelope to prevent clicks
        envelope = np.ones_like(t)
        fade_len = min(int(self.sr * 0.05), len(t) // 2)
        if fade_len > 0:
            envelope[:fade_len] = np.linspace(0, 1, fade_len)
            envelope[-fade_len:] = np.linspace(1, 0, fade_len)
        tone = tone * envelope

        wav_bytes = AudioUtils.numpy_to_wav_bytes(tone.astype(np.float32), sample_rate=self.sr)
        latency = round(time.perf_counter() - start_time, 4)

        result = AudioResult(
            model_id=self.id,
            model_name=self.name,
            model_type=self.model_type,
            provider=self.provider,
            audio_bytes=wav_bytes,
            sample_rate=self.sr,
            format="wav",
            duration_seconds=duration,
            latency_seconds=latency,
            text_processed=cleaned_text,
            char_count=char_count,
            estimated_cost=0.0,
            success=True,
            metadata={"synthetic": True, "f0": f0}
        )
        result.calculate_rtf()
        return result
