import copy

from cs329z_hw1.agent.tool_protocol import run_parse_response, run_render_tools
from cs329z_hw1.agent.tool_registry import ToolRegistry

from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult, ToolSpec

SYSTEM_PROMPT = """
    You are a helpful assistant. Use the tools when you need information or need to perform an action. 
    After each tool call you will receive the result. When you are done, answer in plain text without a tool call.
"""

MAX_MALFORMED = 3
class AgentSession:
    def __init__(self, lm, tools: list[ToolSpec], config: AgentConfig):
        self.lm = lm
        self.registry = ToolRegistry(tools)
        self.config = config
        self.mode = config.mode

        self.transcript: list[dict] = []
        system_content = SYSTEM_PROMPT + "\n\n" + run_render_tools(self.registry.schemas())
        # Messages that are passed to Model
        self.messages = [
            {
                "role": "system", 
                "content": system_content
            }
        ]

    def _result(self, text: str, status: str) -> AgentResult:
         return AgentResult(text=text, status=status, transcript=copy.deepcopy(self.transcript))

    def _report_error(self, message: str) -> None:
         self.transcript.append({"type": "error", "content": message})
         self.messages.append({"role": "user", "content": message})

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def send(self, user_message: str) -> AgentResult:
        self.transcript.append({"type": "user", "content": user_message})
        self.messages.append({"role": "user", "content": user_message})

        turns = 0
        tokens = 0
        malformed = 0

        while True:
            if turns >= self.config.max_turns:
                return self._result("Stop because the model-call limit was reached", "max_turns")
            if tokens >= self.config.token_budget:
                return self._result("Stopped because the token budget was used up", "token_budget")

            turns += 1
            input_tokens = count_message_tokens(self.messages)

            try:
                reply = self.lm(list(self.messages))
            except OutputTruncated as exc:
                tokens += input_tokens + count_tokens(exc.text)
                self._report_error(
                    "Your reply was cut off because it was too long. Send a shorter reply."
                )
                malformed += 1
                continue

            tokens += input_tokens + count_tokens(reply)
            self.transcript.append({"type": "assistant", "content": reply})
            self.messages.append({"role": "assistant", "content": reply})

            parsed = run_parse_response(reply)

            if parsed.error is not None:
                self._report_error(f"Could not parse your reply: {parsed.error}")
                malformed += 1
            elif parsed.tool_call is None:
                return self._result(parsed.text or "The model returned an empty answer.", "done")
            else:
                status = self._run_tool(parsed.tool_call)
                if status in ("unknown_tool", "invalid_args"):
                    malformed += 1
                else:
                    malformed = 0

            if malformed >= MAX_MALFORMED:
                return self._result("Stop because the number of malformed replies excceeds limit.", "malformed")
            
    def _run_tool(self, call) -> str:
        """Execute tool call"""
        self.transcript.append({"type": "tool_call", "name": call.name, "args": copy.deepcopy(call.args)})

        res = self.registry.execute(call.name, call.args)
        self.transcript.append({"type": "tool_result", "name": call.name, "status": res.status, "content": res.content})

        self.messages.append({"role": "user", "content": f"Tool result for {call.name} (status: {res.status}):\n{res.content}"})
        return res.status