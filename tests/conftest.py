import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SDK_DIR = TESTS_DIR.parent  # repository root

if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))
