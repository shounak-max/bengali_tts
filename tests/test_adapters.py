"""
Unit and integration tests for Bengali TTS adapters, registry, and text processor.
"""

import unittest
import os
from src.core.registry import ModelRegistry
from src.core.engine import TTSEngine
from src.utils.text_processor import TextProcessor
from src.db.database import Database


class TestBengaliTTS(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.registry = ModelRegistry.get_instance("config/models.yaml")
        cls.db = Database(db_path="data/test_history.db")
        cls.engine = TTSEngine(registry=cls.registry, db=cls.db, cache_dir="data/test_audio_cache")

    def test_text_processor(self):
        """Test Bengali text normalization and statistics."""
        raw_text = "চিত্ত   যেথা ভয়শূন্য, উচ্চ  যেথা শির।  \n\n\n জ্ঞান যেথা মুক্ত।"
        normalized = TextProcessor.normalize(raw_text)
        self.assertIn("চিত্ত যেথা ভয়শূন্য", normalized)
        
        stats = TextProcessor.get_stats(normalized)
        self.assertTrue(stats["is_bengali"])
        self.assertGreater(stats["char_count"], 0)
        self.assertGreater(stats["word_count"], 0)
        self.assertEqual(stats["sentence_count"], 2)

    def test_registry_loading(self):
        """Test model registry configuration loading."""
        models = self.registry.list_models(only_enabled=True)
        self.assertGreaterEqual(len(models), 4)
        
        edge_cfg = self.registry.get_config("edge_bn_bashkar")
        self.assertIsNotNone(edge_cfg)
        self.assertEqual(edge_cfg.type, "api")

        mms_cfg = self.registry.get_config("mms_bengali_local")
        self.assertIsNotNone(mms_cfg)
        self.assertEqual(mms_cfg.type, "local")

    def test_mock_adapter(self):
        """Test zero-latency mock synthesis."""
        result = self.engine.synthesize_single("mock_tts_benchmark", "বাংলা আমাদের মাতৃভাষা।")
        self.assertTrue(result.success)
        self.assertGreater(len(result.audio_bytes), 0)
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.format, "wav")

    def test_gtts_adapter(self):
        """Test Google Translate Bengali TTS synthesis."""
        result = self.engine.synthesize_single("gtts_bengali", "নমস্কার, কেমন আছেন?")
        self.assertTrue(result.success)
        self.assertGreater(len(result.audio_bytes), 0)
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.format, "mp3")

    def test_edge_tts_adapter(self):
        """Test Microsoft Edge Neural Bengali TTS synthesis."""
        result = self.engine.synthesize_single("edge_bn_bashkar", "বাংলা আমার অহংকার।")
        self.assertTrue(result.success)
        self.assertGreater(len(result.audio_bytes), 0)
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.format, "mp3")

    def test_local_mms_adapter(self):
        """Test Meta MMS-TTS local model synthesis."""
        result = self.engine.synthesize_single("mms_bengali_local", "শুভ অপরাহ্ন।")
        self.assertTrue(result.success)
        self.assertGreater(len(result.audio_bytes), 0)
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.format, "wav")

    def test_database_persistence_and_ratings(self):
        """Test logging runs and subjective evaluation ratings to SQLite."""
        test_run_id = "test_run_123"
        self.db.save_run({
            "id": test_run_id,
            "session_id": "test_sess",
            "timestamp": 1700000000.0,
            "text_prompt": "পরীক্ষামূলক বাক্য।",
            "text_char_count": 20,
            "model_id": "edge_bn_bashkar",
            "model_name": "Edge-TTS — Bashkar Neural (IN)",
            "model_type": "api",
            "provider": "microsoft_edge",
            "voice": "bn-IN-BashkarNeural",
            "latency_seconds": 0.45,
            "duration_seconds": 2.1,
            "real_time_factor": 0.21,
            "sample_rate": 24000,
            "audio_format": "mp3",
            "estimated_cost": 0.0,
            "audio_file_path": "data/audio_cache/test.mp3",
            "status": "success",
            "metadata": {}
        })

        # Save subjective rating
        self.db.save_rating(
            run_id=test_run_id,
            naturalness=5,
            pronunciation=4,
            intelligibility=5,
            notes="Excellent pronunciation",
            tags="Natural Prosody"
        )

        # Query dataframe and leaderboard
        df = self.db.get_dataframe()
        self.assertFalse(df.empty)
        matched = df[df["id"] == test_run_id]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched.iloc[0]["overall_score"], 4.67)

        leaderboard = self.db.get_leaderboard()
        self.assertFalse(leaderboard.empty)


if __name__ == "__main__":
    unittest.main()
