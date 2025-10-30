"""
Utility module for parsing probability values from LLM responses.

This module provides a centralized function for extracting FINAL PROBABILITY values
from text responses, handling various formatting styles including markdown.
"""

import re

# Unified regex for FINAL PROBABILITY with optional markdown and scientific notation
# Matches: 0.75, .5, 1, 1.0, 5e-05, 1e-3, 2E-1, etc.
PROB_RE = re.compile(
    r"(?ixm)"  # flags first: ignorecase, verbose, multiline
    r"(?:\*{1,3}\s*)?"  # optional leading *, **, ***
    r"final[ \t*_`]*probability"
    r"(?:[\s`*]*[:=~\-–—]?[\s`*]*)"  # separator (colon/equals/tilde/dash) possibly inside/outside emphasis
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"  # number
    r"\s*%?"  # optional percent
)


def extract_final_probability(text: str) -> float:
    """
    Extract the final probability from text containing "FINAL PROBABILITY:" pattern.

    Args:
        text: The text to parse for probability values

    Returns:
        float: The extracted probability value between 0.0 and 1.0, or -1 if not found

    Examples:
        >>> extract_final_probability("FINAL PROBABILITY: 0.75")
        0.75
        >>> extract_final_probability("**FINAL PROBABILITY:** 0.545")
        0.545
        >>> extract_final_probability("*FINAL PROBABILITY:* 0.25")
        0.25
        >>> extract_final_probability("No probability here")
        -1
    """
    if not text or not isinstance(text, str):
        return -1

    # Find all matches and take the last one (most recent/final)
    matches = PROB_RE.findall(text)
    if matches:
        try:
            prob = float(matches[-1])
            # Clamp to valid probability range [0.0, 1.0]
            return max(0.0, min(1.0, prob))
        except ValueError:
            pass

    # No valid probability found
    return -1


if __name__ == "__main__":
    # Test cases
    test_cases = [
        "FINAL PROBABILITY: 1.0",
        "FINAL PROBABILITY: 0",
        "FINAL PROBABILITY: 0.75",
        "**FINAL PROBABILITY:** 0.545",
        "**FINAL PROBABILITY**: 0.545",
        "**FINAL ** PROBABILITY**: 0.545",
        "*FINAL PROBABILITY:* 0.25",
        "The answer is clear.\n\n**FINAL PROBABILITY:** 0.37",
        # These should fail
        "No probability here",
        "Random number 0.85 but no final probability",
    ]

    print("Testing probability extraction:")
    for test in test_cases:
        result = extract_final_probability(test)
        print(f"'{test}' -> {result}")
