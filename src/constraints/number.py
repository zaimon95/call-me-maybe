"""Generate a JSON number."""

import math

import numpy as np

from src.constraints.base import Constraint
from src.errors import GenerationError
from src.vocabulary import BoolMask, Vocabulary

DIGITS = frozenset("0123456789")

# Grammar of a JSON number, as a state machine:
#     [space] [-] digits [. digits] [(e|E) [+|-] digits]
# Each state maps a character class to the next state. A character
# that is not listed is refused. Leading zeros ("007") are tolerated:
# the value is converted with float(), so they never reach the output.
TRANSITIONS: dict[str, dict[str, str]] = {
    "start": {"space": "space", "minus": "sign", "digit": "int"},
    "space": {"minus": "sign", "digit": "int"},
    "sign": {"digit": "int"},
    "int": {"digit": "int", "dot": "dot", "exp": "exp"},
    "dot": {"digit": "frac"},
    "frac": {"digit": "frac", "exp": "exp"},
    "exp": {"minus": "exp_sign", "plus": "exp_sign", "digit": "exp_int"},
    "exp_sign": {"digit": "exp_int"},
    "exp_int": {"digit": "exp_int"},
}

# States where the text read so far is a whole number ("12", "1.5",
# "2e10"), as opposed to an unfinished one ("-", "1.", "2e").
COMPLETE_STATES = frozenset({"int", "frac", "exp_int"})


def char_class(char: str) -> str:
    """Return the class of a character, as used in TRANSITIONS."""
    if char in DIGITS:
        return "digit"
    return {
        " ": "space", "-": "minus", "+": "plus", ".": "dot",
        "e": "exp", "E": "exp",
    }.get(char, "other")


# States an integer may never reach: no fraction, no exponent.
NOT_INTEGER_STATES = frozenset({"dot", "exp"})


def run(state: str, text: str, integer: bool = False) -> str | None:
    """Feed text to the state machine; None as soon as it is refused.

    With integer=True, the '.' and 'e' branches are closed.
    """
    for char in text:
        next_state = TRANSITIONS[state].get(char_class(char))
        if next_state is None or (
                integer and next_state in NOT_INTEGER_STATES):
            return None
        state = next_state
    return state


class NumberConstraint(Constraint):
    """Allows only text that stays a valid partial JSON number.

    How the number ENDS: the caller gives the exact text that must
    follow the value in the JSON ("," before another argument, "}"
    after the last one). Once the number is complete, the tokens equal
    to this terminator become allowed; when the model picks one, the
    value is finished. The terminator is part of the generated tokens,
    so the caller continues the JSON right after it.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        terminator: str,
        integer: bool = False,
    ) -> None:
        """Prepare the state machine and the candidate tokens.

        integer=True is used for the "integer" type: digits only (with
        an optional minus), and value() returns an int.
        """
        super().__init__(vocab)
        self.terminator = terminator
        self.integer = integer
        self.state = "start"
        self.number = ""
        self.finished = False
        self.candidates = np.flatnonzero(
            vocab.number_chars_mask | vocab.spaced_number_mask)
        self.terminator_ids = vocab.ids_by_text.get(terminator, [])

    def allowed_mask(self) -> BoolMask:
        """Number tokens that keep the text valid, plus the terminator
        once the number read so far is complete.

        Only ~a few hundred candidates are tested in Python: the masks
        precomputed in Vocabulary already removed every other token.
        """
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        for token_id in self.candidates:
            if run(self.state, self.vocab.texts[token_id],
                   self.integer) is not None:
                mask[token_id] = True
        if self.state in COMPLETE_STATES:
            mask[self.terminator_ids] = True
        return mask

    def advance(self, token_id: int) -> None:
        """Update the state; the terminator token ends the value."""
        super().advance(token_id)
        text = self.vocab.text(token_id)
        if text == self.terminator and self.state in COMPLETE_STATES:
            self.finished = True
            return
        next_state = run(self.state, text, self.integer)
        if next_state is None:
            raise GenerationError(f"token {text!r} breaks the number")
        self.state = next_state
        self.number += text.strip()

    def is_complete(self) -> bool:
        """True once the terminator has been written."""
        return self.finished

    def value(self) -> float | int:
        """Convert to float: the subject expects 2.0, not 2.
        (An "integer" parameter gives an int instead.)

        Raises:
            GenerationError: the number is too large for a float
                (json would write it as Infinity, which is not JSON).
        """
        if self.integer:
            return int(self.number)
        number = float(self.number)
        if not math.isfinite(number):
            raise GenerationError(f"number {self.number!r} is too large")
        return number
