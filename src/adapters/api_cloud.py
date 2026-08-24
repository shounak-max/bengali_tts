"""
Cloud Provider TTS Adapter (Azure Cognitive Services / ElevenLabs / Google Cloud TTS).
Provides enterprise cloud synthesis with graceful fallback & configuration guidance.
"""

import os
import time
import requests
from typing import Tuple
from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor


class CloudAPIAdapter(TTSAdapter):
    """Adapter for commercial Cloud TTS APIs (Azure Speech / ElevenLabs)."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.auth_key_env = config.auth_key_env or "AZURE_SPEECH_KEY"
        self.auth_region_env = config.auth_region_env or "AZURE_SPEECH_REGION"

    @property
    def api_key(self) -> str:
        return os.environ.get(self.auth_key_env, "")

    @property
    def region(self) -> str:
        return os.environ.get(self.auth_region_env, "eastus")

    def check_availability(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, f"API key not set. Please set environment variable '{self.auth_key_env}' in .env"
        return True, f"Cloud API configured (Region: {self.region})"

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize via Azure Cognitive Speech REST API or ElevenLabs.
        """
        start_time = time.perf_counter()
        cleaned_text = TextProcessor.normalize(text)
        char_count = len(cleaned_text)

        if not self.api_key:
            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                success=False,
                error_message=(
                    f"Authentication key missing: '{self.auth_key_env}' is not set. "
                    f"Add your key to the .env file or Settings tab to enable {self.name}."
                )
            )

        voice = params.get("voice", self.config.voice or "bn-IN-BashkarNeural")
        
        try:
            # Azure Cognitive Speech REST API endpoint
            url = f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1"
            headers = {
                "Ocp-Apim-Subscription-Key": self.api_key,
                "Content-Type": "application/ssml+xml",
                "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
                "User-Agent": "AvatarBengaliTTS"
            }
            ssml = f"""<speak version='1.0' xml:lang='{self.config.locale}'>
                <voice xml:lang='{self.config.locale}' name='{voice}'>
                    {cleaned_text}
                </voice>
            </speak>"""

            response = requests.post(url, headers=headers, data=ssml.encode("utf-8"), timeout=20)

            if response.status_code != 200:
                raise ValueError(f"Cloud API returned HTTP {response.status_code}: {response.text}")

            audio_bytes = response.content
            latency = round(time.perf_counter() - start_time, 3)
            duration = AudioUtils.get_audio_duration(audio_bytes, audio_format="wav", sample_rate=self.config.sample_rate)
            cost = self.calculate_cost(char_count)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=audio_bytes,
                sample_rate=self.config.sample_rate,
                format="wav",
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                estimated_cost=cost,
                success=True,
                metadata={"voice": voice, "region": self.region}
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
                error_message=f"Cloud API Error: {str(e)}"
            )
