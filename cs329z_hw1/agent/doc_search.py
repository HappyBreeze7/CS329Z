import re

from cs329z_hw1.pipelines.bm25 import BM25Index
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens
from cs329z_hw1.types import DocWindow, SearchResult

SNIPPET_TOKENS = 150
WINDOW_TOKEN = 1500

def split_into_chunks(doc: dict) -> list[dict]:
    """
    Split the document into chunks separated by blank lines.
    A chunk that only holds headings is merged into the next chunk.
    """
    chunks = []
    chunk, start, has_body = [], 0, False

    def add_chunk():
        chunks.append({
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "line": start,
            "text": "\n".join(chunk) # because \n is removed in splitlines(), so add it back here
        })

    for line_id, line in enumerate(doc["text"].splitlines(), start=1):
        if line.strip():
            if not chunk:
                start = line_id
            chunk.append(line)
            if not line.startswith("#"):
                has_body = True
        elif has_body:
            add_chunk()
            chunk, has_body = [], False

    if chunk:
        add_chunk()

    return chunks

class DocIndex:
    """BM25 over chunks"""

    def __init__(self, docs: list[dict]):
        # dict[str, list[str]]
        self.lines = {
            doc["doc_id"]: doc["text"].splitlines()
            for doc in docs
        }
        # list[dict]
        self.chunks = [
            chunk 
                for doc in docs 
                for chunk in split_into_chunks(doc)
        ]

        self.bm25 = BM25Index([chunk["text"] for chunk in self.chunks])
    
    def search_docs(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        res = []
        # chunk_id is the pos in chunks list
        for chunk_id, _score in self.bm25.search(query, k):
            chunk = self.chunks[chunk_id]
            res.append({
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "snippet": self._snippet(query, chunk["text"]),
                "line": chunk["line"]
            })
        return res

    def read_doc(self, doc_id: str, start_line: int = 1) -> DocWindow:
        if doc_id not in self.lines:
            raise ValueError(f"Unknown doc_id: {doc_id!r}.")
        lines = self.lines[doc_id]
        total_lines_count = len(lines)
        if not 1 <= start_line <= total_lines_count:
            raise ValueError(f"start_line must be between 1 and {total_lines_count}.")

        end_line = start_line
        while end_line < total_lines_count and count_tokens("\n".join(lines[start_line - 1 : end_line + 1])) <= WINDOW_TOKEN:
            end_line += 1

        return {
            "doc_id": doc_id,
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": total_lines_count,
            "text": "\n".join(lines[start_line - 1 : end_line])
        }

    def _snippet(self, query: str, text: str) -> str:
        """Cut chunk's text to the token limit around the rarest query word that it contains
        """
        if count_tokens(text) <= SNIPPET_TOKENS:
            return text

        query_words = set(tokenize(query))
        matches = [
            match for match in re.finditer(r"[a-z0-9]+", text.lower())
            if match.group() in query_words
        ]

        if matches:
            rarest_match = min(matches, key=lambda match: len(self.bm25.inverted_index.get(match.group(), {})))
            keyword_pos = rarest_match.start()
        else:
            keyword_pos = 0

        max_chars = SNIPPET_TOKENS * CHARS_PER_TOKEN
        snippet_start = max(0, min(keyword_pos - max_chars // 3, len(text) - max_chars))
        return text[snippet_start: snippet_start + max_chars]

