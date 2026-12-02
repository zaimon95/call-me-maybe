"""Builds the text context given to the LLM.

The prompt helps the model make GOOD choices; the constraints guarantee
VALID output. Never rely on the prompt for structure.

The context follows Qwen3's chat format (<|im_start|>role ... <|im_end|>)
because the model was trained on it: it then understands "this is an
instruction, now answer". The empty <think></think> block switches off
Qwen3's reasoning mode, so the answer starts right away.
"""

from src.models import FunctionDefinition

ANSWER_START = '{"name": "'

SYSTEM_TEMPLATE = (
    "You are a function-calling assistant. Given a user request, choose "
    "the ONE function below that fulfils it, and extract its arguments "
    "from the request.\n"
    "Answer with a single JSON object: "
    '{{"name": <function name>, "parameters": {{<argument>: <value>}}}}.\n'
    "\n"
    "Available functions:\n"
    "{functions}"
)


def describe_function(function: FunctionDefinition) -> str:
    """Return one readable line per function.

    Example:
        - fn_add_numbers(a: number, b: number) -> number:
          Add two numbers together and return their sum.
    """
    arguments = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items())
    return (
        f"- {function.name}({arguments}) -> {function.returns.type}:\n"
        f"  {function.description}\n"
    )


def build_context(
    user_prompt: str,
    functions: list[FunctionDefinition],
) -> str:
    """Return the text the model continues from.

    It ends with the beginning of the JSON answer ('{"name": "'): the
    model's very next tokens are the function name.
    """
    listing = "".join(describe_function(f) for f in functions)
    system = SYSTEM_TEMPLATE.format(functions=listing)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        f"{ANSWER_START}"
    )
