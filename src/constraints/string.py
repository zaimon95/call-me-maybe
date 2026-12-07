"""Generate a JSON string value, from just after ':' to its terminator."""

import json

import numpy as np

from src.constraints.base import Constraint
from src.errors import GenerationError
from src.vocabulary import ESCAPE_CHARS, BoolMask, Vocabulary


class StringConstraint(Constraint):
    """Allows   [space] " content " terminator

    States, character by character:
        start   -> ' ' -> space ; '"' -> content
        space   -> '"' -> content
        content -> '"' -> closed ; '\\' -> escape ; control -> refused ;
                   anything else -> content
        escape  -> one of ESCAPE_CHARS -> content
        closed  -> the terminator, one character at a time -> done

    Speed: in "content" (where almost all the time is spent), every
    token of vocab.string_safe_mask is valid as is: they are allowed
    in one numpy operation. Only the few tokens holding a quote or a
    backslash are checked character by character.
    """

    def __init__(self, vocab: Vocabulary, terminator: str) -> None:
        """Start before the opening quote."""
        super().__init__(vocab)
        self.terminator = terminator
        self.state = "start"
        self.written = 0
        self.content = ""
        self.special = np.flatnonzero(vocab.string_special_mask)
        self.escapes = np.flatnonzero(vocab.escape_start_mask)
        # Outside the content: tokens with a quote or a backslash, the
        # terminator, and the lone space allowed before the opening quote.
        self.outside = np.concatenate((
            self.special,
            np.asarray(vocab.ids_by_text.get(terminator, []), dtype=int),
            np.asarray(vocab.ids_by_text.get(" ", []), dtype=int),
        ))

    def _step(self, state: str, written: int, char: str) -> tuple[str, int]:
        """Return the state after one character ('refused' if invalid).

        `written` counts the terminator characters already written.
        """
        if state == "start" and char == " ":
            return "space", 0
        if state in ("start", "space"):
            return ("content", 0) if char == '"' else ("refused", 0)
        if state == "content":
            if char == '"':
                return "closed", 0
            if char == "\\":
                return "escape", 0
            return ("refused", 0) if ord(char) < 0x20 else ("content", 0)
        if state == "escape":
            return ("content", 0) if char in ESCAPE_CHARS else ("refused", 0)
        if state == "closed" and char == self.terminator[written]:
            written += 1
            if written == len(self.terminator):
                return "done", written
            return "closed", written
        return "refused", 0

    def _run(self, text: str) -> tuple[str, int, str] | None:
        """Feed a whole token; return (state, written, content added).

        None if one of its characters is refused.
        """
        state, written, added = self.state, self.written, ""
        for char in text:
            previous = state
            state, written = self._step(state, written, char)
            if state == "refused":
                return None
            if previous == "escape" or (
                    previous == "content" and state in ("content", "escape")):
                added += char
        return state, written, added

    def allowed_mask(self) -> BoolMask:
        """Tokens that keep the text a valid beginning of the value."""
        if self.state == "content":
            mask = self.vocab.string_safe_mask.copy()
            candidates = self.special
        elif self.state == "escape":
            mask = np.zeros(self.vocab.size, dtype=np.bool_)
            candidates = self.escapes
        else:
            mask = np.zeros(self.vocab.size, dtype=np.bool_)
            candidates = self.outside
        for token_id in candidates:
            if self._run(self.vocab.texts[token_id]) is not None:
                mask[token_id] = True
        return mask

    def advance(self, token_id: int) -> None:
        """Move the state machine and keep the content (still escaped)."""
        super().advance(token_id)
        result = self._run(self.vocab.text(token_id))
        if result is None:
            raise GenerationError(
                f"token {self.vocab.text(token_id)!r} breaks the string")
        self.state, self.written, added = result
        self.content += added

    def is_complete(self) -> bool:
        """True once the closing quote AND the terminator are written."""
        return self.state == "done"

    def value(self) -> str:
        """Unescape the content: '\\"' -> '"', '\\n' -> newline...

        json.loads does it exactly as JSON defines it.
        """
        result: str = json.loads(f'"{self.content}"')
        return result
