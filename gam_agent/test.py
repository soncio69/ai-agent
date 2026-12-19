from gam_agent.tools.base import FunctionTool
from gam_agent import context


def calculator(expression: str) -> float:
    """Calculate mathematical expressions."""
    return eval(expression)

calc_tool = FunctionTool(calculator)

print(calc_tool.name)           # "calculator"
print(calc_tool.description)    # "Calculate mathematical expressions."
calc_tool(context, expression="1234 * 5678")  # 7006652