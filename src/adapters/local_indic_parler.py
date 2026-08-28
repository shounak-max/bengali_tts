"""
IndicParler TTS Adapter for Bengali (ai4bharat/indic-parler-tts).
Controllable speech synthesis with descriptive text prompts for voice style,
emotion, and pace. Runs locally on CPU or GPU via Hugging Face.
"""

import time
import torch
import numpy as np
from typing import Tuple

from src.core.base_adapter import TTSAdapter, AudioResult, ModelConfig
from src.utils.audio_utils import AudioUtils
from src.utils.text_processor import TextProcessor
from src.utils.proxy_utils import no_proxy_context


class IndicParlerAdapter(TTSAdapter):
    """Adapter for AI4Bharat IndicParler-TTS with controllable voice descriptions."""

    # Class-level cache to avoid reloading the ~1–2 GB model on every call
    _model_cache = {}
    _tokenizer_cache = {}

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.checkpoint = config.checkpoint or "ai4bharat/indic-parler-tts"
        self.device_str = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device_str)
        self._model = None
        self._tokenizer = None

        # Default voice description used when the caller doesn't supply one.
        # IMPORTANT: use the literal keyword tokens IndicParler was fine-tuned against
        # (Narration, Conversation, News, Happy, Sad, Anger, Fear, Surprise, Neutral, Command)
        # rather than free-form adjectives — the model responds to these specific tokens.
        # "Neutral" actively suppresses expressiveness; "Narration" is the safe general default.
        self.default_description = config.default_params.get(
            "description",
            (
                "Aditi speaks in Bengali with Narration emotion, at a clear, "
                "moderate pace. The recording is of very high quality with no "
                "background noise."
            )
        )

    def _load_model(self):
        """Lazy-load model and tokenizer into a class-level cache."""
        import os
        cache_key = self.checkpoint
        if cache_key not in IndicParlerAdapter._model_cache:
            import parler_tts
            from parler_tts import ParlerTTSForConditionalGeneration, ParlerTTSConfig
            from transformers import AutoTokenizer

            # Required workaround for transformers 4.46+ config instantiation
            ParlerTTSConfig.has_no_defaults_at_init = True

            hf_token = os.environ.get("HF_TOKEN", None)

            # Disable broken system proxy during HuggingFace Hub download.
            # After the first download the weights are cached locally (~/.cache/huggingface)
            # and no network access is needed on subsequent calls.
            with no_proxy_context():
                # Load main prompt tokenizer
                tokenizer = AutoTokenizer.from_pretrained(cache_key, token=hf_token)

                # Load model
                from transformers import GenerationConfig
                model = ParlerTTSForConditionalGeneration.from_pretrained(cache_key, token=hf_token)

            model.to(self.device)
            model.eval()
            if getattr(model, "generation_config", None) is None:
                try:
                    model.generation_config = GenerationConfig.from_model_config(model.config)
                except Exception:
                    model.generation_config = GenerationConfig()

            # Load description tokenizer (from text_encoder config if specified)
            try:
                text_encoder_name = getattr(model.config.text_encoder, "_name_or_path", None)
                if text_encoder_name:
                    with no_proxy_context():
                        desc_tokenizer = AutoTokenizer.from_pretrained(text_encoder_name, token=hf_token)
                else:
                    desc_tokenizer = tokenizer
            except Exception:
                desc_tokenizer = tokenizer

            IndicParlerAdapter._tokenizer_cache[cache_key] = {
                "prompt": tokenizer,
                "description": desc_tokenizer
            }
            IndicParlerAdapter._model_cache[cache_key] = model

        self._tokenizer = IndicParlerAdapter._tokenizer_cache[cache_key]
        self._model = IndicParlerAdapter._model_cache[cache_key]

    def check_availability(self) -> Tuple[bool, str]:
        """Check whether parler_tts can be imported."""
        try:
            import parler_tts  # noqa: F401
            return True, f"IndicParler-TTS Ready (Device: {self.device_str})"
        except ImportError:
            return False, (
                "parler-tts package not installed. "
                "Run: pip install git+https://github.com/huggingface/parler-tts.git"
            )

    def synthesize(self, text: str, **params) -> AudioResult:
        """
        Synthesize Bengali speech with IndicParler-TTS.

        Extra keyword arguments
        -----------------------
        description : str
            Natural-language description embedding the trained emotion/style keyword tokens.
            IndicParler-Bengali was fine-tuned on these specific tokens — embed them literally:

            Emotion tokens : Happy, Sad, Anger, Fear, Disgust, Surprise, Neutral
            Style tokens   : Narration, Conversation, News, Command, Proper Noun

            Good examples (embed the token word directly):
              - "A female speaker with Happy emotion, warm and uplifting delivery, moderate pace."
              - "Speaker uses Sad emotion, slow and subdued Bengali speech, high quality recording."
              - "A male News anchor voice, professional and measured pace, very clear pronunciation."
              - "Narration style, female voice, expressive and engaging, high quality audio."

        temperature : float (default 1.0)
            Sampling temperature. Higher = more expressive/varied; lower = more deterministic.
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

        description = params.get("description", self.default_description)

        try:
            self._load_model()

            desc_tok = self._tokenizer["description"]
            prompt_tok = self._tokenizer["prompt"]

            # Tokenize description (controls voice characteristics)
            input_ids = desc_tok(
                description, return_tensors="pt"
            ).input_ids.to(self.device)

            # Tokenize the Bengali transcript
            prompt_input_ids = prompt_tok(
                cleaned_text, return_tensors="pt"
            ).input_ids.to(self.device)

            # Generate audio waveform.
            # do_sample=True enables sampling-based decoding (expressive, varied output).
            # Greedy decoding (the default when do_sample is not set) trends toward
            # low-variance, monotone output regardless of the description prompt.
            temperature = float(params.get("temperature", 1.0))
            with torch.no_grad():
                generation = self._model.generate(
                    input_ids=input_ids,
                    prompt_input_ids=prompt_input_ids,
                    do_sample=True,
                    temperature=temperature,
                )

            audio_arr = generation.cpu().numpy().squeeze()
            if audio_arr.ndim == 0 or len(audio_arr) == 0:
                raise ValueError("Model returned empty waveform.")

            sampling_rate = int(
                getattr(self._model.config, "sampling_rate", self.config.sample_rate)
            )

            wav_bytes = AudioUtils.numpy_to_wav_bytes(audio_arr.astype(np.float32), sample_rate=sampling_rate)
            latency = round(time.perf_counter() - start_time, 3)
            duration = round(len(audio_arr) / float(sampling_rate), 3)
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
                    "description": description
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
                error_message=f"IndicParler-TTS error: {str(e)}"
            )
