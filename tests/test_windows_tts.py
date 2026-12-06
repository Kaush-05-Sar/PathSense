
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audio.tts_engine import TTSEngine


if __name__ == "__main__":

    speaker = TTSEngine(rate=0, volume=100)

    messages = [
        "First test. A person is detected.",
        "Second test. A car is detected.",
        "Third test. An obstacle is detected.",
        "Fourth test. PathSense is working."
    ]

    for message in messages:
        print("Speaking:", message)
        speaker.speak(message)

    print("All speech tests completed.")