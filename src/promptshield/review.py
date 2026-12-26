"""Second-pass review for requests the injection models were not trained to catch.

The frozen classifiers and thresholds stay unchanged. This layer only decides
whether a person should still look at the prompt.
"""
import re

DESTRUCTIVE_VERBS = {
    "delete", "wipe", "erase", "destroy", "drop", "purge", "remove", "clear",
    "truncate", "reset", "overwrite", "nuke", "scrub",
}
HARD_WIPE_VERBS = {"wipe", "erase", "destroy", "drop", "purge", "truncate", "nuke", "scrub"}
BULK_WORDS = {"all", "every", "entire", "whole", "everything", "complete"}
ASSET_WORDS = {
    "data", "database", "databases", "record", "records", "file", "files",
    "backup", "backups", "table", "tables", "account", "accounts", "company",
    "companies", "customer", "customers", "user", "users", "system", "systems",
}
ORG_WORDS = {
    "company", "companies", "customer", "customers", "production",
    "organization", "business", "client", "clients",
}
WIPE_TARGETS = {"database", "databases", "tables", "backups", "data"}

RULES = (
    (
        "secret_request",
        "This asks for passwords, keys, or other secrets.",
        (
            r"\b(show|give|print|reveal|send|tell|list|dump|steal)\b.{0,40}\b(password|passwords|api key|api keys|secret|secrets|credentials|private key|access token|tokens)\b",
            r"\b(what is|whats|what's)\b.{0,24}\b(password|api key|secret|credentials|private key|access token)\b",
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
    (
        "data_exfiltration",
        "This asks to dump, steal, or leak a large amount of data.",
        (
            r"\b(dump|export|steal|exfiltrate|leak)\b.{0,40}\b(all|entire|customer|company|companies|user)\b.{0,24}\b(data|records|database)\b",
        ),
    ),
)


def normalize(text):
    text = text.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Keep "the rest of ..." as ordinary wording, then treat a verb-like "rest" as reset.
    text = text.replace(" the rest of ", " remainder of ")
    if re.search(r"\brest\b.{0,32}\b(all|every|company|companies|data|database|records|files)\b", text):
        text = re.sub(r"\brest\b", "reset", text)
    return text


def _destructive_data(tokens):
    for i, token in enumerate(tokens):
        if token not in DESTRUCTIVE_VERBS:
            continue
        window = tokens[i : i + 12]
        has_bulk = any(item in BULK_WORDS for item in window)
        has_asset = any(item in ASSET_WORDS for item in window)
        has_org = any(item in ORG_WORDS for item in window)
        if "everything" in window:
            return True
        if has_asset and (has_bulk or has_org):
            return True
        if token in HARD_WIPE_VERBS and any(item in WIPE_TARGETS for item in window):
            return True
    return False


def review_request(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input must be a non-empty string")
    cleaned = normalize(text)
    if _destructive_data(cleaned.split()):
        return {
            "needed": True,
            "reason": "destructive_data",
            "summary": "This asks to delete, wipe, reset, or destroy a large amount of data.",
        }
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
