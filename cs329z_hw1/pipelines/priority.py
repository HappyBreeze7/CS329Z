import json
import re

from cs329z_hw1.types import Email, LMCallable

VALID_CATEGORIES = {"urgent", "normal", "ignore"}

SYSTEM_PROMPT = """
You are an email priority classification assistant.

Classify the email into exactly one of these categories:
- urgent: Requires prompt attention or action. Delaying a response
  could cause significant problems or missed opportunities.
- normal: Relevant email that deserves attention, but does not require
  immediate action.
- ignore: Spam, irrelevant content, unsolicited promotions, or emails
  that do not require the recipient's attention.

Evaluate the actual content and context of the email.
Do not classify an email as urgent merely because it contains
words such as "urgent" or "ASAP".

Return ONLY a JSON object in this format:
{
    "category": "urgent",
    "reason": "A brief explanation of the classification."
}

The category must be exactly one of: urgent, normal, ignore.
The reason must be a non-empty string.
"""

def _parse_response(response: str) -> dict:
    """
    Parse and validate model response and return a valid result.
    """
    fallback = {
        "category": "unknown",
        "reason": "The model did not provide a valid priority classification.",
    }

    if not isinstance(response, str) or not response.strip():
        return fallback
    
    text = response.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            category = str(parsed.get("category", "")).strip().lower()
            reason = parsed.get("reason", "")

            if category in VALID_CATEGORIES:
                if not isinstance(reason, str) or not reason.strip():
                    reason = f"The model classifed this email as {category}."
                else:
                    reason = reason.strip()
                return {
                    "category": category,
                    "reason": reason
                }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    labels = re.findall(
        r"\b(?:category|classification)\s*:\s*(urgent|normal|ignore)\b",
        text,
        re.IGNORECASE,
    )
    if len(labels) == 1:
        category = labels.pop().lower()
        return {
            "category": category,
            "reason": text if text else f"Classfied as {category}."
        }

    return fallback


def classify_priority(email: Email, lm: LMCallable) -> dict:
    """
    Classify one email using the provided language model.
    """

    email_content = f"""
    From: {email.get("from", "")}
    To: {", ".join(email.get("to", []))}
    Date: {email.get("date", "")}
    Subject: {email.get("subject", "")}
    Email Body:
    {email.get("body", "")}
    """

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": email_content
        }
    ]
    response = lm(messages)
    return _parse_response(response)