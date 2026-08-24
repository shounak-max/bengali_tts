"""
TTS Synthesis Engine.
Coordinates text processing, multi-model concurrent execution, audio caching, and DB logging.
"""

import os
import uuid
import time
from typing import List, Dict, Any, Optional, Callable
import concurrent.futures

from src.core.base_adapter import AudioResult, TTSAdapter
from src.core.registry import ModelRegistry
from src.utils.text_processor import TextProcessor
from src.utils.audio_utils import AudioUtils
from src.db.database import Database


class TTSEngine:
    """Engine orchestrating synthesis runs across multiple adapters."""

    def __init__(self,
                 registry: Optional[ModelRegistry] = None,
                 db: Optional[Database] = None,
                 cache_dir: str = "data/audio_cache"):
        self.registry = registry or ModelRegistry.get_instance()
        self.db = db or Database()
        self.cache_dir = cache_dir
        AudioUtils.ensure_dir(self.cache_dir)

    def synthesize_single(self,
                          model_id: str,
                          text: str,
                          session_id: str = "",
                          save_to_db: bool = True,
                          **params) -> AudioResult:
        """Run synthesis for a single model."""
        adapter = self.registry.get_adapter(model_id)
        if not adapter:
            return AudioResult(
                model_id=model_id,
                model_name=model_id,
                model_type="unknown",
                provider="unknown",
                success=False,
                error_message=f"Model ID '{model_id}' not found in registry."
            )

        cleaned_text = TextProcessor.normalize(text)
        result = adapter.synthesize(cleaned_text, **params)
        
        # Save audio file to disk if successful
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        if result.success and result.audio_bytes:
            audio_path = AudioUtils.save_audio(
                result.audio_bytes,
                output_dir=self.cache_dir,
                prefix=f"{model_id}",
                ext=result.format
            )
            result.audio_file_path = audio_path
        else:
            audio_path = ""

        # Persist to database
        if save_to_db:
            run_record = {
                "id": run_id,
                "session_id": session_id,
                "timestamp": result.timestamp,
                "text_prompt": cleaned_text,
                "text_char_count": result.char_count,
                "model_id": result.model_id,
                "model_name": result.model_name,
                "model_type": result.model_type,
                "provider": result.provider,
                "voice": result.metadata.get("voice", ""),
                "latency_seconds": result.latency_seconds,
                "duration_seconds": result.duration_seconds,
                "real_time_factor": result.real_time_factor,
                "sample_rate": result.sample_rate,
                "audio_format": result.format,
                "estimated_cost": result.estimated_cost,
                "audio_file_path": audio_path,
                "status": "success" if result.success else "error",
                "error_message": result.error_message,
                "metadata": result.metadata
            }
            self.db.save_run(run_record)
            result.metadata["run_id"] = run_id

        return result

    def synthesize_batch(self,
                         model_ids: List[str],
                         text: str,
                         session_id: str = "",
                         progress_callback: Optional[Callable[[str, str, Optional[AudioResult]], None]] = None,
                         parallel: bool = False,
                         **params) -> Dict[str, AudioResult]:
        """
        Run synthesis across multiple selected models.
        Supports sequential or parallel execution with live progress callbacks.
        """
        results: Dict[str, AudioResult] = {}
        cleaned_text = TextProcessor.normalize(text)

        if parallel:
            # Parallel execution across models
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(model_ids))) as executor:
                future_to_model = {
                    executor.submit(self.synthesize_single, mid, cleaned_text, session_id, True, **params): mid
                    for mid in model_ids
                }
                for future in concurrent.futures.as_completed(future_to_model):
                    mid = future_to_model[future]
                    try:
                        res = future.result()
                        results[mid] = res
                        if progress_callback:
                            progress_callback(mid, "done" if res.success else "error", res)
                    except Exception as e:
                        err_res = AudioResult(
                            model_id=mid,
                            model_name=mid,
                            model_type="unknown",
                            provider="unknown",
                            success=False,
                            error_message=f"Execution error: {str(e)}"
                        )
                        results[mid] = err_res
                        if progress_callback:
                            progress_callback(mid, "error", err_res)
        else:
            # Sequential execution
            for mid in model_ids:
                if progress_callback:
                    progress_callback(mid, "running", None)
                try:
                    res = self.synthesize_single(mid, cleaned_text, session_id, True, **params)
                    results[mid] = res
                    if progress_callback:
                        progress_callback(mid, "done" if res.success else "error", res)
                except Exception as e:
                    err_res = AudioResult(
                        model_id=mid,
                        model_name=mid,
                        model_type="unknown",
                        provider="unknown",
                        success=False,
                        error_message=f"Execution error: {str(e)}"
                    )
                    results[mid] = err_res
                    if progress_callback:
                        progress_callback(mid, "error", err_res)

        return results
