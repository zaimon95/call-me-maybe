"""Pick exactly one string among a fixed set (e.g. function names)."""

import numpy as np

from src.constraints.base import Constraint
from src.vocabulary import BoolMask, Vocabulary


class ChoiceConstraint(Constraint):
    """Allows only tokens keeping the text a prefix of some option.

    Options that are prefixes of each other ("fn_add" / "fn_add_numbers")
    are ambiguous: after "fn_add", is the value finished? Pass a
    `terminator` that cannot appear inside an option (the closing quote
    '"' for a JSON string) and the ambiguity disappears: the model has
    to write either 'fn_add"' or 'fn_add_numbers"'.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        options: list[str],
        terminator: str = "",
    ) -> None:
        """Store the options, each followed by the terminator."""
        super().__init__(vocab)
        self.terminator = terminator
        self.targets = [option + terminator for option in options]

    def allowed_mask(self) -> BoolMask:
        """Allow every token that is a prefix of what is left to write.

        Instead of testing ~150k tokens, we list the few strings that
        could come next (every prefix of every remaining suffix) and
        look them up in vocab.ids_by_text.
        """
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        for target in self.targets:
            if not target.startswith(self.generated):
                continue
            rest = target[len(self.generated):]
            for end in range(1, len(rest) + 1):
                ids = self.vocab.ids_by_text.get(rest[:end])
                if ids:
                    mask[ids] = True
        return mask

    def is_complete(self) -> bool:
        """Finished when the text is a whole target and nothing longer
        can still be reached from it (only possible without terminator).
        """
        if self.generated not in self.targets:
            return False
        return not any(
            target != self.generated and target.startswith(self.generated)
            for target in self.targets)

    def value(self) -> str:
        """Return the chosen option, without its terminator."""
        return self.generated[:len(self.generated) - len(self.terminator)]
