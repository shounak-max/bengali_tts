"""TTS Adapters Package."""

from src.adapters.api_edge import EdgeTTSAdapter
from src.adapters.api_gtts import GTTSAdapter
from src.adapters.local_mms import LocalMMSAdapter
from src.adapters.local_custom import LocalCustomAdapter
from src.adapters.api_cloud import CloudAPIAdapter
from src.adapters.mock_adapter import MockTTSAdapter
from src.adapters.local_indic_parler import IndicParlerAdapter

__all__ = [
    "EdgeTTSAdapter",
    "GTTSAdapter",
    "LocalMMSAdapter",
    "LocalCustomAdapter",
    "CloudAPIAdapter",
    "MockTTSAdapter",
    "IndicParlerAdapter"
]
