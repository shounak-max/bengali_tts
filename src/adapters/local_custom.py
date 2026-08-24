"""
Generic Local Checkpoint Adapter for custom Bengali models (VITS, FastSpeech2, PyTorch).
Allows users to point to a local weights directory or custom HuggingFace repo.
"""

import os
import time
import torch
import numpy as np
from typing import Tuple
from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor


class LocalCustomAdapter(TTSAdapter):
    """Adapter for user-defined local PyTorch / HuggingFace checkpoints."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.checkpoint_path = config.checkpoint_path or config.checkpoint or ""
        self.device_str = config.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def check_availability(self) -> Tuple[bool, str]:
        if not self.checkpoint_path:
            return False, "Checkpoint path not configured. Specify path in models.yaml or Settings."
        if not os.path.exists(self.checkpoint_path) and not "/" in self.checkpoint_path:
            return False, f"Path '{self.checkpoint_path}' does not exist on disk."
        return True, f"Custom Local Model Ready ({self.checkpoint_path})"

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize using custom checkpoint.
        If custom path points to a Hugging Face VITS checkpoint, loads dynamically.
        """
        start_time = time.perf_counter()
        cleaned_text = TextProcessor.normalize(text)
        char_count = len(cleaned_text)

        checkpoint_path = params.get("checkpoint_path", self.checkpoint_path)

        if not checkpoint_path:
            return AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                success=False,
                error_message="No checkpoint path provided. Please configure checkpoint_path in Settings or models.yaml."
            )

        try:
            from transformers import VitsModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
            model = VitsModel.from_pretrained(checkpoint_path)
            device = torch.device(self.device_str)
            model.to(device)
            model.eval()

            inputs = tokenizer(cleaned_text, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output = model(**inputs)
                waveform = output.waveform

            arr = waveform.cpu().float().numpy().squeeze()
            sr = getattr(model.config, "sampling_rate", self.config.sample_rate)
            wav_bytes = AudioUtils.numpy_to_wav_bytes(arr, sample_rate=sr)

            latency = round(time.perf_counter() - start_time, 3)
            duration = round(len(arr) / float(sr), 3)

            result = AudioResult(
                model_id=self.id,
                model_name=self.name,
                model_type=self.model_type,
                provider=self.provider,
                audio_bytes=wav_bytes,
                sample_rate=sr,
                format="wav",
                duration_seconds=duration,
                latency_seconds=latency,
                text_processed=cleaned_text,
                char_count=char_count,
                success=True,
                metadata={"checkpoint_path": checkpoint_path}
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
                error_message=f"Custom local model error: {str(e)}"
            )
