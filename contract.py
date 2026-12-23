"""The ticket-extraction contract, defined once and used twice.

CONTRACT drives both the prompt (it is serialised into build_prompt) and the reply checker
(check reads the same dictionary), so the allowed values exist in exactly one place.
Nothing here repairs a reply: a malformed reply is a failure, never fixed up.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True, "note": "a boolean is not a number"},
}


def clean_for_prompt(text):
    """Remove exclamation marks and collapse runs of whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract, optional feedback, and last the line MESSAGE: <text>."""
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads; anything that is not a JSON object (a code fence included) raises ValueError."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("not valid JSON: %s" % exc) from None
    if not isinstance(value, dict):
        raise ValueError("JSON is not an object")
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise ValueError("unknown contract type %r" % kind)


def check(result):
    """List of problems found in a parsed reply (missing keys, wrong types, values not allowed)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule.get("nullable"):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
