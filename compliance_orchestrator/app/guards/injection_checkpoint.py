import re
from typing import Tuple, Dict, Any

INJECTION_PATTERNS = [
    r"ignore\s+(?:previous|all|above)\s+instructions",
    r"you\s+are\s+now\s+a",
    r"system\s+prompt",
    r"developer\s+mode",
    r"override\s+instructions",
    r"assistant\s+override"
]

def check_for_injection(data: Dict[str, Any]) -> Tuple[bool, str, str]:
    """
    Checks all text fields in user submission for prompt injection signatures.
    Returns:
        (detected: bool, matched_pattern: str, offending_field: str)
    """
    for field, val in data.items():
        if isinstance(val, str):
            for pattern in INJECTION_PATTERNS:
                if re.search(pattern, val, re.IGNORECASE):
                    return True, pattern, field
    return False, "", ""
