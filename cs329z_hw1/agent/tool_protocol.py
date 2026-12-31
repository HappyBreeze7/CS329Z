import json

from cs329z_hw1.types import ParsedResponse, ToolCall

START_TAG = "<tool_call>"
END_TAG = "</tool_call>"

def run_render_tools(schemas: list[dict]) -> str:
    tools_list_jsonStr = json.dumps(
        schemas,
        ensure_ascii=False,
        indent=2
    )

    return f"""
    You have access to the following tools:
    {tools_list_jsonStr}

    Each tool has a name, description, and JSON Schema parameters.

    To call a tool, output exactly one tool call using the format:

    {START_TAG}
    {{
        "name": "tool_name",
        "args": {{
            "argument_name": "argument_value"
        }}
    }}
    {END_TAG}

    The name must match an available tool.
    The args must follow that tool's parameters schema.
    You may include ordinary text before or after the tool call.
    Return at most one tool call per reply.
    Do not invent tools or arguments.
    """

def run_parse_response(text: str) -> ParsedResponse:
    prefix, start, body = text.partition(START_TAG)

    # No tool call
    if not start:
        return ParsedResponse(text=text.strip())

    def fail(errorMsg: str) -> ParsedResponse:
        return ParsedResponse(text=prefix.strip(), error=errorMsg)

    body = body.lstrip()
    try:
        data, json_end = json.JSONDecoder().raw_decode(body)
    except(ValueError, RecursionError):
        return fail("Malformed or incomplete tool call JSON.")

    # Tool call is in wrong format
    if not isinstance(data, dict):
        return fail("Tool call must be a JSON object.")

    name, args = data.get("name"), data.get("args")
    if not isinstance(name, str) or not isinstance(args, dict):
        return fail("Tool call must contain a string name and dict args.")

    tail = body[json_end:].lstrip()
    if tail.startswith(END_TAG):
        suffix = tail.removeprefix(END_TAG) # the remaingin plain text
        if START_TAG in suffix:
            return fail("Multiple tool calls are not allowed.")
    # eg, tail is </tool__, or tail is "", in this case, tool call is still complete in JSON format
    elif END_TAG.startswith(tail):
        suffix = ""
    else:
        return fail("Missing or malformed closing tool-call tag.")

    return ParsedResponse(
        text=(prefix + suffix).strip(), 
        tool_call=ToolCall(name=name, args=args)
    ) 

def run_format_tool_call(text: str, call: ToolCall) -> str:
    payload = json.dumps(
        {
            "name": call.name,
            "args": call.args
        },
        ensure_ascii=False,
        indent=2
    )

    prefix = text.strip()
    if prefix:
        return f"{prefix}\n\n{START_TAG}\n{payload}\n{END_TAG}"
    
    return f"{START_TAG}\n{payload}\n{END_TAG}"