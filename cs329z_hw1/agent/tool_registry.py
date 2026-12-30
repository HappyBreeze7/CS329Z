from jsonschema import Draft202012Validator, ValidationError
from cs329z_hw1.types import ToolSpec, ToolResult

class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]):
        #tool lookup
        self.tools = {tool.name: tool for tool in tools}
        #keep the registered order using a shallow copy
        self.tool_list = list(tools)

    def schemas(self) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
            for tool in self.tool_list
        ] 
    
    def validate(self, name: str, args: dict) -> ToolResult | None:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(status="unknown_tool", content=f"Unknown tool: {name}")

        try:
            validator = Draft202012Validator(tool.parameters)
            validator.validate(args)
        except ValidationError as exc:
            return ToolResult(status="invalid_args", content=str(exc))
        except Exception as exc:
            return ToolResult(status="invalid_args", content=f"Iinvalid arguments: {exc}")
        return None
        
    def execute(self, name: str, args: dict) -> ToolResult:
        validation_result = self.validate(name, args)
        if validation_result is not None:
            return validation_result

        tool = self.tools[name]
        try:
            res = tool.fn(**args)
            return ToolResult(status="ok", content=str(res))
        except Exception as exc:
            return ToolResult(status="tool_error", content=f"Tool execution failed: {exc}")