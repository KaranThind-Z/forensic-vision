#!/usr/bin/env python3
"""
Fixes control character escaping in equations and builds generate_progress_report_ii.py cleanly.
"""

import sys
from pathlib import Path

# We can sanitize any equation text to ensure no raw control characters exist before adding to docx.

def sanitize_text_for_xml(text):
    # Strip any control characters like \x0b (vertical tab), \x00, etc.
    return "".join(ch for ch in text if ch >= ' ' or ch in '\n\r\t')

print("Fixing equation escaping in build_clean_generator.py...")
