"""High level: one natural-language prompt -> one FunctionCall.

The JSON answer is written in pieces. Some pieces are FORCED (we append
them ourselves, the model has no choice), the others are GENERATED
under a constraint. For fn_add_numbers(a, b):

    {"name": "          forced    (end of the context, prompt_builder)
    fn_add_numbers"     generated (ChoiceConstraint, terminator '"')
    , "parameters": {"a":   forced
     2,                 generated (NumberConstraint, terminator ',')
     "b":               forced
     3}                 generated (NumberConstraint, terminator '}')
    }                   forced

Contract shared by every VALUE constraint: it starts right after the
':' of its key (so it may begin with a space) and it ends with its
terminator, which the model writes itself.
"""

from typing import Any

from llm_sdk import Small_LLM_Model

from src.constraints import (
    BooleanConstraint,
    ChoiceConstraint,
    Constraint,
    NumberConstraint,
    StringConstraint,
)
from src.decoder import ConstrainedDecoder
from src.errors import CallMeMaybeError, SchemaError
from src.models import FunctionCall, FunctionDefinition, ParameterSpec
from src.prompt_builder import build_context
from src.vocabulary import Vocabulary

# Value used for an argument that could not be generated (see fallback).
DEFAULT_VALUES: dict[str, Any] = {
    "number": 0.0,
    "integer": 0,
    "string": "",
    "boolean": False,
}


class FunctionCaller:
    """Chooses the function and its arguments with the LLM."""

    def __init__(
        self,
        model: Small_LLM_Model,
        vocab: Vocabulary,
        functions: list[FunctionDefinition],
    ) -> None:
        """Store dependencies and index functions by name."""
        self.model = model
        self.vocab = vocab
        self.functions = {f.name: f for f in functions}
        self.decoder = ConstrainedDecoder(model)

    def _encode(self, text: str) -> list[int]:
        """Text -> token ids (wraps model.encode, returns a plain list).

        encode() returns a tensor of shape [1, n] (a batch of one
        sequence): keep the only row and convert it to Python ints.
        """
        tensor = self.model.encode(text)
        ids: list[int] = tensor[0].tolist()
        return ids

    def _constraint_for(
        self,
        spec: ParameterSpec,
        terminator: str,
    ) -> Constraint:
        """Return a fresh constraint matching a parameter type.

        A new object every time: a constraint remembers what it has
        generated, so it can never be reused for another value.
        This is THE place to touch to support a new type (and the
        ParamType Literal in models.py).

        Raises:
            SchemaError: the type has no constraint yet.
        """
        match spec.type:
            case "number":
                return NumberConstraint(self.vocab, terminator)
            case "integer":
                return NumberConstraint(self.vocab, terminator, integer=True)
            case "string":
                return StringConstraint(self.vocab, terminator)
            case "boolean":
                return BooleanConstraint(self.vocab, terminator)
            case _:
                raise SchemaError(f"type {spec.type!r} is not supported yet")

    def call(self, user_prompt: str) -> FunctionCall:
        """Translate one prompt into a function call.

        Phase 1 - choose the function name.
        Phase 2 - generate each argument, in the order of the definition.
        """
        context = build_context(user_prompt, list(self.functions.values()))
        ids = self._encode(context)

        name_choice = ChoiceConstraint(
            self.vocab, list(self.functions), terminator='"')
        name, ids = self.decoder.generate(ids, name_choice)
        function = self.functions[name]

        names = list(function.parameters)
        if not names:
            return FunctionCall(prompt=user_prompt, name=name, parameters={})

        parameters: dict[str, Any] = {}
        forced = ', "parameters": {'
        try:
            for index, arg_name in enumerate(names):
                if index > 0:
                    forced = " "
                ids += self._encode(f'{forced}"{arg_name}":')
                is_last = index == len(names) - 1
                constraint = self._constraint_for(
                    function.parameters[arg_name], "}" if is_last else ",")
                parameters[arg_name], ids = self.decoder.generate(
                    ids, constraint)
        except CallMeMaybeError:
            # Keep the arguments already generated, default the rest.
            return self.fallback(user_prompt, name, parameters)
        return FunctionCall(
            prompt=user_prompt, name=name, parameters=parameters)

    def fallback(
        self,
        user_prompt: str,
        name: str | None = None,
        known: dict[str, Any] | None = None,
    ) -> FunctionCall:
        """Build a schema-valid call when generation failed.

        Every prompt MUST get one entry, in the input order: the
        moulinette pairs answers and expected calls by position, so a
        missing entry would shift (and fail) every following one.
        The function is the one already chosen if any (else the first
        one); missing arguments get a neutral value of the right type.
        """
        function = self.functions.get(name or "") or next(
            iter(self.functions.values()))
        known = known or {}
        parameters = {
            arg: known.get(arg, DEFAULT_VALUES.get(spec.type, ""))
            for arg, spec in function.parameters.items()
        }
        return FunctionCall(
            prompt=user_prompt, name=function.name, parameters=parameters)
