"""
Google Translate TTS (gTTS) Adapter for Bengali.
Free cloud-based synthesis supporting standard Bengali ('bn').
"""

import time
import io
from gtts import gTTS
from typing import Tuple
from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor
from src.utils.proxy_utils import no_proxy_context


class GTTSAdapter(TTSAdapter):
    """Adapter for Google Translate Text-to-Speech."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.lang = config.voice or "bn"

    def check_availability(self) -> Tuple[bool, str]:
        return True, "Google Translate TTS Ready"

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize Bengali text using Google Translate TTS.
        """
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
                error_message="Input text is empty."
            )

        slow = params.get("slow", self.config.default_params.get("slow", False))
        tld = params.get("tld", "com")

        try:
            tts = gTTS(text=cleaned_text, lang=self.lang, tld=tld, slow=slow)
            bio = io.BytesIO()
            # Disable broken system proxy so requests bypasses it and connects directly.
            with no_proxy_context():
                tts.write_to_fp(bio)
            bio.seek(0)
            audio_bytes = bio.read()

            latency = round(time.perf_counter() - start_time, 3)
            duration = AudioUtils.get_audio_duration(audio_bytes, audio_format="mp3", sample_rate=self.config.sample_rate)
            cost = self.calculate_cost(char_count)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=audio_bytes,
                sample_rate=self.config.sample_rate,
                format="mp3",
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                estimated_cost=cost,
                success=True,
                metadata={
                    "lang": self.lang,
                    "slow": slow,
                    "tld": tld
                }
            )
            result.calculate_rtf()
            return result

        except Exception as e:
            latency = round(time.perf_counter() - start_time, 3)
            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                success=False,
                error_message=f"gTTS synthesis error: {str(e)}"
            )
