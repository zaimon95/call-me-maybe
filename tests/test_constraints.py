"""Tests for constraints, WITHOUT the model.

A tiny fake vocabulary is written to a temporary file, encoded exactly
like Qwen's (GPT-2 byte-level characters), so these tests run in a few
milliseconds and show precisely which tokens are allowed at each step.
Run with: uv run pytest
"""

import json
from pathlib import Path

import pytest

from src.constraints import (
    BooleanConstraint,
    ChoiceConstraint,
    Constraint,
    NumberConstraint,
    StringConstraint,
)
from src.errors import GenerationError
from src.vocabulary import Vocabulary, _unicode_to_byte

TOKENS = [
    # function names
    "fn", "_add", "_numbers", '"', "f", "_",
    # booleans
    "tr", "ue", "true", "false",
    # numbers
    "0", "1", "2", "3", "12", "-", ".", "e", "E", "+", " ", " 4", " -",
    # terminators and noise
    ",", "}", "},", "hello", " hello",
    # strings
    ' "', '",', '"}', '"Hi', " world", "\\", '\\"', "n", "\n", 'a"b',
    '""', "é",
    # spaced booleans
    " true", " false",
]


@pytest.fixture
def vocab(tmp_path: Path) -> Vocabulary:
    """Write TOKENS as a Qwen-style vocab file and load it."""
    char_of = {byte: char for char, byte in _unicode_to_byte().items()}

    def encode(text: str) -> str:
        return "".join(char_of[byte] for byte in text.encode("utf-8"))

    path = tmp_path / "vocab.json"
    content = {encode(text): index for index, text in enumerate(TOKENS)}
    path.write_text(json.dumps(content), encoding="utf-8")
    return Vocabulary(str(path), len(TOKENS) + 2)


def allowed(constraint: Constraint) -> set[str]:
    """Texts of the tokens allowed at this step."""
    mask = constraint.allowed_mask()
    return {constraint.vocab.text(i) for i in range(len(mask)) if mask[i]}


def feed(constraint: Constraint, *texts: str) -> None:
    """Advance the constraint with the tokens having these texts."""
    for text in texts:
        assert text in allowed(constraint), (constraint.generated, text)
        constraint.advance(TOKENS.index(text))


# --------------------------------------------------------------------------
# ChoiceConstraint
# --------------------------------------------------------------------------

def test_choice_only_prefixes(vocab: Vocabulary) -> None:
    """At the start, only beginnings of an option are allowed."""
    choice = ChoiceConstraint(vocab, ["fn_add", "fn_add_numbers"], '"')
    assert allowed(choice) == {"fn", "f"}


def test_choice_short_option(vocab: Vocabulary) -> None:
    """'fn_add' then the quote: finished, value without the quote."""
    choice = ChoiceConstraint(vocab, ["fn_add", "fn_add_numbers"], '"')
    feed(choice, "fn", "_add")
    assert allowed(choice) == {"_numbers", "_", '"'}
    assert not choice.is_complete()
    feed(choice, '"')
    assert choice.is_complete()
    assert choice.value() == "fn_add"


def test_choice_long_option(vocab: Vocabulary) -> None:
    """The longer name is still reachable after the shorter one."""
    choice = ChoiceConstraint(vocab, ["fn_add", "fn_add_numbers"], '"')
    feed(choice, "fn", "_add", "_numbers", '"')
    assert choice.value() == "fn_add_numbers"


def test_choice_without_terminator(vocab: Vocabulary) -> None:
    """Booleans need no terminator: neither is a prefix of the other."""
    choice = ChoiceConstraint(vocab, ["true", "false"])
    feed(choice, "tr", "ue")
    assert choice.is_complete()
    assert choice.value() == "true"


# --------------------------------------------------------------------------
# NumberConstraint
# --------------------------------------------------------------------------

def test_number_start(vocab: Vocabulary) -> None:
    """A number can start with a digit, a minus or one space; never
    with '.', 'e', '+' or the terminator."""
    number = NumberConstraint(vocab, ",")
    assert allowed(number) == {
        "0", "1", "2", "3", "12", "-", " ", " 4", " -"}


def test_number_simple(vocab: Vocabulary) -> None:
    """'12' then ',': the terminator is only allowed once complete."""
    number = NumberConstraint(vocab, ",")
    feed(number, "12")
    assert "," in allowed(number)
    feed(number, ",")
    assert number.is_complete()
    assert number.value() == 12.0


def test_number_terminator_not_allowed_too_early(vocab: Vocabulary) -> None:
    """After '-', '1.' or '2e' the number is unfinished."""
    for prefix in (["-"], ["1", "."], ["2", "e"]):
        number = NumberConstraint(vocab, ",")
        feed(number, *prefix)
        assert "," not in allowed(number)


def test_number_negative_decimal(vocab: Vocabulary) -> None:
    """' -3.0}' with a leading space: the space is not in the value."""
    number = NumberConstraint(vocab, "}")
    feed(number, " -", "3", ".", "0", "}")
    assert number.value() == -3.0


def test_number_exponent(vocab: Vocabulary) -> None:
    """'1e+2' is 100.0; a second exponent is refused."""
    number = NumberConstraint(vocab, "}")
    feed(number, "1", "e", "+", "2")
    assert "e" not in allowed(number)
    feed(number, "}")
    assert number.value() == 100.0


def test_number_refuses_invalid(vocab: Vocabulary) -> None:
    """No second dot, no double minus, no space in the middle."""
    number = NumberConstraint(vocab, ",")
    feed(number, "1", ".", "2")
    assert "." not in allowed(number)
    assert " 4" not in allowed(number)
    minus = NumberConstraint(vocab, ",")
    feed(minus, "-")
    assert "-" not in allowed(minus)


def test_number_too_large(vocab: Vocabulary) -> None:
    """1e999 is not a finite float: it would be written as Infinity."""
    number = NumberConstraint(vocab, "}")
    feed(number, "1", "e", "3", "3", "3", "}")
    with pytest.raises(GenerationError):
        number.value()


# --------------------------------------------------------------------------
# StringConstraint
# --------------------------------------------------------------------------

def test_string_must_open_with_quote(vocab: Vocabulary) -> None:
    """Before the opening quote: a lone space, or tokens starting with
    a quote or a space + quote. '",' is valid: a string starting with
    ','."""
    string = StringConstraint(vocab, ",")
    assert allowed(string) == {" ", '"', ' "', '"Hi', '""', '",', '"}'}


def test_string_space_then_quote(vocab: Vocabulary) -> None:
    """The space and the opening quote can come as two tokens."""
    string = StringConstraint(vocab, "}")
    feed(string, " ", '"Hi', '"}')
    assert string.value() == "Hi"


def test_string_simple(vocab: Vocabulary) -> None:
    """' "' + 'hello' + ' world' + '",' gives 'hello world'."""
    string = StringConstraint(vocab, ",")
    feed(string, ' "', "hello", " world", '",')
    assert string.is_complete()
    assert string.value() == "hello world"


def test_string_quote_glued_to_content(vocab: Vocabulary) -> None:
    """A token can open the string AND start its content."""
    string = StringConstraint(vocab, "}")
    feed(string, '"Hi', '"}')
    assert string.value() == "Hi"


def test_string_empty(vocab: Vocabulary) -> None:
    """The empty string is a valid value."""
    string = StringConstraint(vocab, "}")
    feed(string, '""', "}")
    assert string.value() == ""


def test_string_refuses_raw_control_and_inner_quote(vocab: Vocabulary) -> None:
    """A raw newline is invalid JSON; 'a"b' would close then break."""
    string = StringConstraint(vocab, ",")
    feed(string, '"')
    assert "\n" not in allowed(string)
    assert 'a"b' not in allowed(string)
    assert "é" in allowed(string)


def test_string_escapes(vocab: Vocabulary) -> None:
    """'\\"' is a quote inside the text, '\\' + 'n' a newline."""
    string = StringConstraint(vocab, "}")
    feed(string, '"', '\\"', "hello", "\\", "n", '"}')
    assert string.value() == '"hello\n'


def test_string_terminator_only_after_closing(vocab: Vocabulary) -> None:
    """',' inside the string is content, not the end of the value."""
    string = StringConstraint(vocab, ",")
    feed(string, '"', ",")
    assert not string.is_complete()
    feed(string, '"', ",")
    assert string.is_complete()
    assert string.value() == ","


# --------------------------------------------------------------------------
# BooleanConstraint
# --------------------------------------------------------------------------

def test_boolean_with_space(vocab: Vocabulary) -> None:
    """' true' then the terminator gives True."""
    boolean = BooleanConstraint(vocab, "}")
    feed(boolean, " true", "}")
    assert boolean.is_complete()
    assert boolean.value() is True


def test_boolean_false_in_pieces(vocab: Vocabulary) -> None:
    """'false' then ',' gives False; nothing else is allowed before."""
    boolean = BooleanConstraint(vocab, ",")
    assert "hello" not in allowed(boolean)
    feed(boolean, "false", ",")
    assert boolean.value() is False


# --------------------------------------------------------------------------
# NumberConstraint, integer mode
# --------------------------------------------------------------------------

def test_integer_refuses_dot_and_exponent(vocab: Vocabulary) -> None:
    """An "integer" parameter: no '.', no 'e', value is an int."""
    number = NumberConstraint(vocab, "}", integer=True)
    feed(number, " -", "12")
    assert "." not in allowed(number)
    assert "e" not in allowed(number)
    feed(number, "}")
    value = number.value()
    assert value == -12 and isinstance(value, int)
