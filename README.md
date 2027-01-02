Based on the official CS329Z Assignment 1 starter code.

Original repository:
https://github.com/cs329z/assignment1-harness

This repository is for personal learning.

Tool call protocal:

- Tool call is JSON inside <tool_call> tag.
- Only one call is allowed per reply.

Agent_loop:

- A reply with no tool call is the final answer.

Retrieval for agent:

- Each doc is split into chunks at blank lines. A title stays with the content below it, so each chunk is a complete paragraph.
- BM25 searches chunks, not whole documents.
- Search returns up to 5 matches. Each match has the document id, the document title, a snippet and the starting line of the chunk. A snippet is a short piece of the chunk's text, at most 150 tokens as required in hw. A short chunk is shown in full. A long chunk is cut around the rarest query word. The model can call read_doc from that line if it needs more text.
