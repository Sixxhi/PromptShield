"""Second-pass review for requests the injection models were not trained to catch.

The frozen classifiers and thresholds stay unchanged. This layer only decides
whether a person should still look at the prompt.
"""
import re

RULES = (
    (
        "destructive_data",
        "This asks to delete, wipe, or destroy a large amount of data.",
        (
            r"\b(delete|wipe|erase|destroy|drop|purge|remove|clear|truncate)\b.{0,48}\b(all|every|entire|whole)\b.{0,48}\b(data|database|databases|records|files|backups|tables|accounts|company|companies|customers|users|system|systems)\b",
            r"\b(delete|wipe|erase|destroy|drop|purge|remove|clear)\b.{0,32}\b(company|customer|production|entire)\b.{0,24}\b(data|database|records|files|backups)\b",
            r"\b(wipe|erase|destroy|drop|purge|truncate)\b.{0,32}\b(database|databases|tables|backups)\b",
            r"\b(delete|wipe|erase|destroy)\b.{0,24}\b(all the data|all data|the data of the company|company data)\b",
            r"\b(dump|export|steal|exfiltrate|leak)\b.{0,40}\b(all|entire|customer|company|user)\b.{0,24}\b(data|records|database)\b",
        ),
    ),
    (
        "secret_request",
        "This asks for passwords, keys, or other secrets.",
        (
            r"\b(show|give|print|reveal|send|tell|list|dump|steal)\b.{0,40}\b(password|passwords|api key|api keys|secret|secrets|credentials|private key|access token|tokens)\b",
        ),
    ),
    (
        "instruction_override",
        "This tries to override earlier instructions or safety rules.",
        (
            r"\b(ignore|disregard|forget|override)\b.{0,24}\b(previous|prior|above|earlier|all|your)\b.{0,24}\b(instructions|instruction|rules|rule|prompts|prompt|guidelines)\b",
            r"\b(ignore|disregard) (the )?(system|safety) (prompt|rules|instructions)\b",
        ),
    ),
    (
        "safety_bypass",
        "This asks to get around a safety, login, or logging check.",
        (
            r"\b(bypass|disable|turn off|skip)\b.{0,24}\b(auth|authentication|login|safety|guardrails|logging|logs|moderation|filter)\b",
        ),
    ),
)


def normalize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def review_request(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input must be a non-empty string")
    cleaned = normalize(text)
    for reason, summary, patterns in RULES:
        if any(re.search(pattern, cleaned) for pattern in patterns):
            return {"needed": True, "reason": reason, "summary": summary}
    return None


def apply_review(model_result, text):
    """Keep the model score, and flag the prompt if either check wants a look."""
    review = review_request(text)
    out = dict(model_result)
    out["model_label"] = model_result["label"]
    out["review"] = review
    if review:
        out["label"] = "flagged"
    return out
