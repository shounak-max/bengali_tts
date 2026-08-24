"""
Microsoft Edge-TTS Adapter for Bengali Neural voices.
Supports 4 high-quality neural voices (Bangladesh and India locales).
"""

import asyncio
import time
import io
import edge_tts
from typing import Tuple
from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor


class EdgeTTSAdapter(TTSAdapter):
    """Adapter for Microsoft Edge Neural TTS API."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.voice = config.voice or "bn-IN-BashkarNeural"

    def check_availability(self) -> Tuple[bool, str]:
        """Edge TTS is free and ready if internet connection is available."""
        return True, f"Edge-TTS Ready ({self.voice})"

    async def _synthesize_async(self, text: str, voice: str, rate: str, pitch: str, volume: str) -> bytes:
        """Async synthesis helper using edge-tts Communicate."""
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume
        )
        audio_stream = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_stream.write(chunk["data"])
        
        audio_stream.seek(0)
        return audio_stream.read()

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize Bengali text using Microsoft Edge Neural TTS.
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
                error_message="Input text is empty after normalization."
            )

        voice = params.get("voice", self.voice)
        rate = params.get("rate", self.config.default_params.get("rate", "+0%"))
        pitch = params.get("pitch", self.config.default_params.get("pitch", "+0Hz"))
        volume = params.get("volume", self.config.default_params.get("volume", "+0%"))

        try:
            # Handle asyncio in various thread contexts
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        audio_bytes = pool.submit(
                            asyncio.run,
                            self._synthesize_async(cleaned_text, voice, rate, pitch, volume)
                        ).result()
                else:
                    audio_bytes = loop.run_until_complete(
                        self._synthesize_async(cleaned_text, voice, rate, pitch, volume)
                    )
            except RuntimeError:
                audio_bytes = asyncio.run(
                    self._synthesize_async(cleaned_text, voice, rate, pitch, volume)
                )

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
                    "voice": voice,
                    "rate": rate,
                    "pitch": pitch,
                    "locale": self.config.locale,
                    "region": self.config.region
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
                error_message=f"Edge-TTS synthesis error: {str(e)}"
            )
