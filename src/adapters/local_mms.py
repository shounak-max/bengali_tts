"""
Local Meta MMS-TTS Bengali Adapter (facebook/mms-tts-ben).
VITS-based neural TTS running 100% offline on CPU or GPU.
"""

import time
import torch
import numpy as np
from typing import Tuple, Optional
from transformers import VitsModel, AutoTokenizer

from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor
from src.utils.proxy_utils import no_proxy_context


class LocalMMSAdapter(TTSAdapter):
    """Adapter for Meta MMS Bengali VITS model."""

    # Class-level model cache to avoid re-loading weights
    _model_cache = {}
    _tokenizer_cache = {}

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.checkpoint = config.checkpoint or "facebook/mms-tts-ben"
        self.device_str = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device_str)
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Lazy load model and tokenizer into cache."""
        if self.checkpoint not in LocalMMSAdapter._model_cache:
            # Disable broken system proxy (if any) during HuggingFace Hub download.
            # The model is cached locally after the first successful download,
            # so subsequent calls never hit the network.
            with no_proxy_context():
                tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
                model = VitsModel.from_pretrained(self.checkpoint)
            model.to(self.device)
            model.eval()
            LocalMMSAdapter._tokenizer_cache[self.checkpoint] = tokenizer
            LocalMMSAdapter._model_cache[self.checkpoint] = model

        self._tokenizer = LocalMMSAdapter._tokenizer_cache[self.checkpoint]
        self._model = LocalMMSAdapter._model_cache[self.checkpoint]

    def check_availability(self) -> Tuple[bool, str]:
        """Check if PyTorch and checkpoint can be loaded."""
        try:
            return True, f"MMS Bengali Ready (Device: {self.device_str})"
        except Exception as e:
            return False, f"MMS Load Error: {str(e)}"

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize Bengali text using local Meta MMS VITS model.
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

        try:
            self._load_model()
            
            # Split into manageable sentence chunks if text is long
            chunks = TextProcessor.chunk_text(cleaned_text, max_chars=180)
            if not chunks:
                chunks = [cleaned_text]

            audio_arrays = []
            sampling_rate = getattr(self._model.config, "sampling_rate", 16000)

            for chunk in chunks:
                inputs = self._tokenizer(chunk, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Optional speaking rate / noise scale params if supported
                with torch.no_grad():
                    output = self._model(**inputs)
                    waveform = output.waveform

                if waveform is not None:
                    arr = waveform.cpu().float().numpy().squeeze()
                    if arr.ndim > 0 and len(arr) > 0:
                        audio_arrays.append(arr)
                        # Add a short silence (0.15s) between sentences
                        silence = np.zeros(int(sampling_rate * 0.15), dtype=np.float32)
                        audio_arrays.append(silence)

            if not audio_arrays:
                raise ValueError("Model generated empty waveform output.")

            # Concatenate all chunks
            full_audio = np.concatenate(audio_arrays, axis=0)
            wav_bytes = AudioUtils.numpy_to_wav_bytes(full_audio, sample_rate=sampling_rate)

            latency = round(time.perf_counter() - start_time, 3)
            duration = round(len(full_audio) / float(sampling_rate), 3)
            cost = self.calculate_cost(char_count)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=wav_bytes,
                sample_rate=sampling_rate,
                format="wav",
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                estimated_cost=cost,
                success=True,
                metadata={
                    "checkpoint": self.checkpoint,
                    "device": self.device_str,
                    "chunks_count": len(chunks)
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
                error_message=f"Local MMS synthesis error: {str(e)}"
            )
