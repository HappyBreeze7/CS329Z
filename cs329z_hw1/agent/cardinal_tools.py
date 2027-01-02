import functools
import json

from cs329z_hw1 import data
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index
from cs329z_hw1.pipelines.digest import digest
from cs329z_hw1.pipelines.email_qa import email_qa
from cs329z_hw1.agent.doc_search import DocIndex
from cs329z_hw1.types import AgentConfig, ToolSpec

DESCRIPTIONS = {
    "search_emails": "Search the email archive. Returns ids, dates, senders and subjects.",
    "read_email": "Read one email by its id.",
    "email_qa": "Answer a question using the email archive.",
    "daily_digest": "Summarize the emails of one day. date is YYYY-MM-DD.",
    "search_docs": "Search the company documents (policies, handbook, specs). Returns doc_id, title, snippet and line. Policies change over time, so check for a newer document.",
    "read_doc": "Read part of a company document. Set start_line to the line from search_docs.",
    "run_terminal": "Run a shell command.",
    "remember": "Save a fact to memory.",
    "recall": "Look up saved facts.",
    "ask_user": "Ask the user a question.",
}

def build_tools(tools: list[ToolSpec] | None, config: AgentConfig, lm) -> list[ToolSpec]:
    functionDict = _make_funcs(config, lm)
    
    if tools is None:
        names = list(CARDINAL_TOOLS)
        result = []
    else:
        names = []
        if config.user is not None:
            names.append("ask_user")
        if config.memory_dir is not None:
            names += ["remember", "recall"]
        result = list(tools)

    result += [
        cardinal_spec(name, DESCRIPTIONS[name], functionDict[name])
        for name in names
    ]
    return result


def _make_funcs(config: AgentConfig, lm) -> dict:
    """Return a dict mapping each toolName to its func"""
    aux_lm = config.aux_lm if config.aux_lm is not None else lm

    def answer_question(question: str) -> str:
        """Run email_qa and return the results in JSON"""
        return json.dumps(email_qa(question, _search_top_k_email, aux_lm))
    
    def daily_digest(date: str) -> str:
        return digest(data.emails_on(date), aux_lm)

    # dict[str, Callable[..., str]]
    functionDict = {name: _place_holder for name in CARDINAL_TOOLS}
    functionDict.update(
        search_emails=search_emails,
        read_email=read_email_by_id,
        email_qa=answer_question,
        daily_digest=daily_digest,
        search_docs=search_docs,
        read_doc=read_doc
    )
    return functionDict

def _place_holder(**kargs):
    raise NotImplementedError("This tool is not implemented yet.")


@functools.lru_cache(maxsize=1)
def _email_index():
    """Load the emails and build email index once"""
    emails = data.load_emails()
    index = BM25Index([data.email_text(email) for email in emails])
    email_by_id_dict = {email["id"]: email for email in emails}

    return emails, index, email_by_id_dict

def _search_top_k_email(query: str, k: int) -> list:
    emails, index, _ = _email_index()
    return [
        emails[doc_id] #doc_id is equal to the email pos in email list
        for doc_id, _score in index.search(query, k)
    ]

def search_emails(query: str, k: int = 5) -> str:
        """return the top-k matches in JSON"""
        results = [
            {
                "id": email["id"],
                "date": email["date"],
                "from": email["from"],
                "subject": email["subject"]
            }
            for email in _search_top_k_email(query, k)
        ]
        return json.dumps(results)

def read_email_by_id(email_id: str) -> str:
    """Return one email in JSON"""
    _, _, email_by_id_dict = _email_index()
    return json.dumps(email_by_id_dict[email_id])


@functools.lru_cache(maxsize=1)
def _doc_indx():
    return DocIndex(data.load_docs())

def search_docs(query: str, k: int = 5) -> str:
    return json.dumps(_doc_indx().search_docs(query, k))

def read_doc(doc_id: str, start_line: int = 1) -> str:
    w = _doc_indx().read_doc(doc_id, start_line)
    header = f"{doc_id}, line {w['start_line']}-{w['end_line']} of {w['total_lines']}"
    return f"{header}\n{w['text']}"