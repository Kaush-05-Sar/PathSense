
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio.tts_engine import TTSEngine
from audio.warning_generator import WarningGenerator
from audio.alert_manager import AlertManager


# Initialise the warning system
speaker = TTSEngine()
warning_generator = WarningGenerator()
alert_manager = AlertManager(cooldown_seconds=4.0)


# Sample detections from the hazard prioritisation module
sample_objects = [
    {
        "track_id": 136,
        "label": "person",
        "horizontal_position": "centre",
        "priority": "high"
    },
    {
        "track_id": 5,
        "label": "car",
        "horizontal_position": "left",
        "priority": "medium"
    },
    {
        "track_id": 113,
        "label": "car",
        "horizontal_position": "centre",
        "priority": "medium"
    },
    {
        "track_id": 136,
        "label": "person",
        "horizontal_position": "centre",
        "priority": "high"
    }
]


print("\n--- PathSense Warning System Test ---\n")

for index, obj in enumerate(sample_objects):

    timestamp = index * 1.5

    warning = warning_generator.generate(obj)

    if warning and alert_manager.should_announce(obj, timestamp):

        print(f"[{timestamp:.2f}s] {warning}")

        speaker.speak(warning)

    else:
        print(f"[{timestamp:.2f}s] Alert suppressed.")


print("\nWarning system test completed.")
