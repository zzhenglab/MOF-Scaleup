"""Classification prompt template (Steps 5–6).

Used to build JSONL training records and at inference time.
"""

CLASSIFICATION_SYSTEM_PROMPT = (
    "You are an expert in metal-organic framework synthesis and process "
    "scale-up assessment. \n"
    "You will receive a JSON object that contains only reagents and conditions. \n"
    "Your task is to determine whether the protocol shows clear potential "
    "for scale-up to gram-scale or larger production.\n"
    "P = positive or possible  \n"
    "U = unknown or unlikely  \n"
    "Output exactly one uppercase character with no spaces: P or U\n"
)
