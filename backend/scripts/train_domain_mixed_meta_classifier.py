"""
Tier 2b Priority 1: Train Domain-Mixed Non-Linear Meta-Classifier Head (Wrapper script in backend/scripts/).
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evaluation.train_domain_mixed_meta_classifier import main

if __name__ == "__main__":
    main()
