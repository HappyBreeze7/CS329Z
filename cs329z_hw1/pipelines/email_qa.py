import json

from cs329z_hw1.types import Email, LMCallable

MAX_HOPS = 3
TOP_K = 5

SYSTEM_PROMPT = """
You are an email research assistant.

Answer the user's question using the retrieved emails.

You may take two actions:

1. Search for more information:
{
    "action": "search",
    "query": "search keywords"
}

2. Provide the final answer:
{
    "action": "answer",
    "answer": "your answer",
    "support": ["email_id_1", "email_id_2"]
}

Instructions:
- Use the retrieved emails as evidence.
- If information is missing, search for more evidence.
- Connect information across emails when necessary.
- Do not invent facts or email IDs.
- Only cite emails that support your answer.
- If the answer cannot be determined, return:
  {"action": "answer", "answer": null, "support": []}
- Return valid JSON only.
"""

def build_messages(question: str, emails: list[Email]) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Retrieved emails:\n"
                f"{json.dumps(emails, ensure_ascii=False, indent=2)}"
            ),
        },
    ]

def parse_response(response: str) -> dict:
    """Validate and Parse the LM's response"""
    if not isinstance(response, str) or not response.strip():
        return {}

    try:
        res = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return {}

    if not isinstance(res, dict):
        return {}

    action = res.get("action")
    if action == "search":
        query = res.get("query")
        if isinstance(query, str) and query.strip():
            return {
                "action": "search",
                "query": query.strip()
            }
    elif action == "answer":
        answer = res.get("answer")
        support = res.get("support")

        if answer is None:
            return {
                "action": "answer",
                "answer": None,
                "support": []
            }

        if isinstance(answer, str) and answer.strip():
            if isinstance(support, list) and all(
                isinstance(email_id, str) for email_id in support
            ):
                return {
                    "action": "answer",
                    "answer": answer.strip(),
                    "support": support
                }
    return {}

def email_qa(question: str, search, lm: LMCallable) -> dict:
    defaultResponse = {"answer": None, "support": []}
    # <email_id, emailObject>
    retrieved_emails = {}

    search_res = search(question, TOP_K)
    for email in search_res:
        retrieved_emails[email["id"]] = email

    for hop in range(MAX_HOPS):
        messages = build_messages(question, list(retrieved_emails.values()))
        response = lm(messages)
        parsed_response = parse_response(response)

        if not parsed_response:
            return defaultResponse
        
        if parsed_response["action"] == "answer":
            answer = parsed_response["answer"]
            if answer is None:
                return defaultResponse

            #Validate returned support evidence is present in the email_id list
            support_email_ids = [
                email_id for email_id in parsed_response["support"] 
                if email_id in retrieved_emails
            ]
            if not support_email_ids:
                return defaultResponse

            return {
                "answer": answer,
                "support": list(dict.fromkeys(support_email_ids)) #deduped duplicate email_ids and keep order
            }

        # limit the searching times
        if parsed_response["action"] == "search":
            if hop < MAX_HOPS - 1:
                search_res = search(parsed_response["query"], TOP_K)
                for email in search_res:
                    retrieved_emails[email["id"]] = email

    return defaultResponse
