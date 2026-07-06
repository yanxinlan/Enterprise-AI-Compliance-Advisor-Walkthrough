from typing import Dict, Tuple

CONFIDENCE_LOOKUP: Dict[Tuple[str, str, str], Dict[str, str]] = {
    ("HIGH", "HIGH", "HIGH"): {
        "MeansForYou": "This finding is well-supported: it matches what we'd expect, points to real regulatory wording, and the explanation is consistent with that wording.",
        "Action": "Proceed with your standard review. Confirm the finding and move on."
    },
    ("HIGH", "HIGH", "LOW"): {
        "MeansForYou": "The finding quotes real regulatory wording, but the overall explanation may go further than what that wording actually supports.",
        "Action": "Read the full regulation passage yourself before accepting the conclusion — don't rely on the quote alone. This is the case most likely to look solid at a glance but not hold up."
    },
    ("HIGH", "LOW", "HIGH"): {
        "MeansForYou": "The explanation looks accurate and on-topic, but we couldn't confirm the exact wording quoted came directly from the regulation text.",
        "Action": "A quick check is enough — this is usually a paraphrasing mismatch, not a wrong conclusion."
    },
    ("HIGH", "LOW", "LOW"): {
        "MeansForYou": "We couldn't confirm the quoted wording, and the explanation doesn't clearly match what the regulation covers.",
        "Action": "Treat this finding as unverified. Read the regulation directly and form your own view before relying on it."
    },
    ("LOW", "HIGH", "HIGH"): {
        "MeansForYou": "Our system found this article to be a strong match for your submission, but the assessment concluded it doesn't apply — and that conclusion is well-supported by real regulatory wording.",
        "Action": "Take a second look to confirm the \"doesn't apply\" conclusion. The reasoning holds up, but this is exactly the kind of case worth a second set of eyes."
    },
    ("LOW", "HIGH", "LOW"): {
        "MeansForYou": "This article was a strong match, and the assessment said it doesn't apply — but that reasoning, while quoting real wording, may not fully hold up.",
        "Action": "Review this one directly against the regulation. Don't accept the \"doesn't apply\" conclusion without checking it yourself."
    },
    ("LOW", "LOW", "HIGH"): {
        "MeansForYou": "This article was a strong match and marked as not applicable. We couldn't confirm the quoted wording, though the overall reasoning seems consistent with the regulation.",
        "Action": "Spot-check this one — likely a citation issue rather than a wrong conclusion, but confirm before moving on."
    },
    ("LOW", "LOW", "LOW"): {
        "MeansForYou": "This article was a strong match, marked as not applicable, and we couldn't verify either the quoted wording or the reasoning behind that conclusion.",
        "Action": "Highest priority for manual review. Read the regulation yourself — don't rely on this finding's conclusion in either direction."
    }
}

def lookup_confidence(s1: str, s2: str, s3: str) -> Dict[str, str]:
    return CONFIDENCE_LOOKUP.get((s1, s2, s3), {
        "MeansForYou": "Unknown confidence combination.",
        "Action": "Manual verification required."
    })
