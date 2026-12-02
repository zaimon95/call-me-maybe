"""Mapping between token ids and the real text they represent.

Qwen uses byte-level BPE: the vocab file stores tokens with special
characters ("Ġ" for a space, "Ċ" for a newline...). Constraints must
compare against the REAL text, so this module decodes every token once
at startup and precomputes numpy masks used at each generation step.
"""

import json
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from src.errors import ModelError

BoolMask = npt.NDArray[np.bool_]

# Every character that may appear somewhere in a JSON number.
NUMBER_CHARS = frozenset("0123456789-+.eE")

# Characters allowed right after a backslash in a JSON string. The
# \uXXXX form is left out on purpose: the model can write any Unicode
# character directly, so it is never needed.
ESCAPE_CHARS = frozenset('"\\/bfnrt')


def _unicode_to_byte() -> dict[str, int]:
    """Return the GPT-2 table: printable character -> original byte.

    Bytes that are already printable keep their own character; the
    others (space, control bytes...) are given chr(256), chr(257)...
    in increasing order. So 0x20 (space) -> "Ġ", 0x0A (newline) -> "Ċ".
    """
    printable = (
        set(range(ord("!"), ord("~") + 1))
        | set(range(ord("¡"), ord("¬") + 1))
        | set(range(ord("®"), ord("ÿ") + 1))
    )
    table = {chr(byte): byte for byte in printable}
    shift = 0
    for byte in range(256):
        if byte not in printable:
            table[chr(256 + shift)] = byte
            shift += 1
    return table


def _load_token_to_id(vocab_path: str) -> dict[str, int]:
    """Read the vocab JSON file ({"token": id, ...}).

    Raises:
        ModelError: missing, unreadable or malformed file.
    """
    try:
        with open(vocab_path, encoding="utf-8") as file:
            data: Any = json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelError(
            f"{vocab_path}: cannot read vocabulary: {error}") from error
    if not isinstance(data, dict):
        raise ModelError(f"{vocab_path}: vocabulary is not a JSON object")
    return data


class Vocabulary:
    """Decoded vocabulary plus precomputed token categories."""

    def __init__(self, vocab_path: str, vocab_size: int) -> None:
        """Load the vocab file and build all lookup structures.

        Args:
            vocab_path: Path returned by get_path_to_vocab_file().
            vocab_size: Number of logits returned by the model (can be
                larger than the vocab file: extra ids are never valid).

        Raises:
            ModelError: the vocabulary file cannot be used.

        Tokens that hold only part of a multi-byte character (half of
        an "é" for example) cannot be decoded alone: they become "�"
        and their ids are kept in self.partial_ids.
        """
        self.size: int = vocab_size
        self.texts: list[str] = [""] * vocab_size
        self.partial_ids: set[int] = set()
        to_byte = _unicode_to_byte()
        for token, token_id in _load_token_to_id(vocab_path).items():
            if not isinstance(token_id, int) or not 0 <= token_id < self.size:
                continue
            try:
                raw = bytes(to_byte[char] for char in token)
            except KeyError:
                raw = token.encode("utf-8")
            try:
                self.texts[token_id] = raw.decode("utf-8")
            except UnicodeDecodeError:
                self.texts[token_id] = raw.decode("utf-8", errors="replace")
                self.partial_ids.add(token_id)
        self._build_masks()

    def _build_masks(self) -> None:
        """Precompute boolean masks over the whole vocabulary.

        Each mask has one True/False per token id. They are computed
        once here, so that at each generation step a constraint only
        combines arrays instead of looping over ~150k tokens in Python.

        - usable_mask: real tokens (not empty, not a partial character).
        - number_chars_mask: only characters that can appear in a JSON
          number. Whether the ORDER is valid ("1.2.3"?) is checked by
          NumberConstraint itself.
        - spaced_number_mask: one leading space, then only number
          characters (" ", " 4", " -"...): BPE often glues the space
          that follows ':' to the first characters of the value.
        - string_safe_mask: can go inside a JSON string as is: no quote,
          no backslash, no control character.
        - quote_mask: contains a double quote (candidates to close a
          string).
        - string_special_mask: contains a quote or a backslash, and no
          control character: the only tokens StringConstraint has to
          check character by character (open, close, escape).
        - escape_start_mask: starts with a character that may follow
          a backslash (n, t, ", \\ ...): candidates after a "\\".

        Also builds ids_by_text: real text -> ids of the usable tokens
        with exactly that text (several ids can share the same text).
        """
        self.usable_mask = self._mask(
            lambda token_id, text:
                text != "" and token_id not in self.partial_ids)
        self.number_chars_mask = self.usable_mask & self._mask(
            lambda _, text: all(char in NUMBER_CHARS for char in text))
        self.spaced_number_mask = self.usable_mask & self._mask(
            lambda _, text: text.startswith(" ")
            and all(char in NUMBER_CHARS for char in text[1:]))
        self.string_safe_mask = self.usable_mask & self._mask(
            lambda _, text: not any(
                char in '"\\' or ord(char) < 0x20 for char in text))
        self.quote_mask = self.usable_mask & self._mask(
            lambda _, text: '"' in text)
        no_control = self._mask(
            lambda _, text: all(ord(char) >= 0x20 for char in text))
        self.string_special_mask = self.usable_mask & no_control & self._mask(
            lambda _, text: '"' in text or "\\" in text)
        self.escape_start_mask = self.usable_mask & no_control & self._mask(
            lambda _, text: text[:1] in ESCAPE_CHARS)
        self.ids_by_text: dict[str, list[int]] = {}
        for token_id in np.flatnonzero(self.usable_mask):
            text = self.texts[token_id]
            self.ids_by_text.setdefault(text, []).append(int(token_id))

    def _mask(self, keep: Callable[[int, str], bool]) -> BoolMask:
        """Build a mask: True for every token id where keep() is True."""
        return np.fromiter(
            (keep(token_id, text) for token_id, text in enumerate(self.texts)),
            dtype=np.bool_,
            count=self.size,
        )

    def text(self, token_id: int) -> str:
        """Return the real text of one token."""
        return self.texts[token_id]
