import sys
from pathlib import Path

# Let test modules import helpers from each other (e.g. test_trial uses test_data.fake_frames).
sys.path.insert(0, str(Path(__file__).parent))
