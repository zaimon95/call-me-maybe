"""Generate a JSON boolean, from just after ':' to its terminator."""

from src.constraints.base import Constraint
from src.constraints.choice import ChoiceConstraint
from src.vocabulary import BoolMask, Vocabulary


class BooleanConstraint(Constraint):
    """A ChoiceConstraint between "true" and "false", in disguise.

    The options also exist with a leading space, because the value
    starts right after ':' (same contract as the other value
    constraints). The terminator is part of the choice.

    It WRAPS a ChoiceConstraint instead of inheriting from it:
    ChoiceConstraint.value() returns a str, this one returns a bool,
    and mypy refuses a subclass that changes a method's return type.
    """

    def __init__(self, vocab: Vocabulary, terminator: str) -> None:
        """Build the underlying choice."""
        super().__init__(vocab)
        self.choice = ChoiceConstraint(
            vocab, ["true", "false", " true", " false"], terminator)

    def allowed_mask(self) -> BoolMask:
        """Same tokens as the underlying choice."""
        return self.choice.allowed_mask()

    def advance(self, token_id: int) -> None:
        """Keep both texts in step (ours is used in error messages)."""
        super().advance(token_id)
        self.choice.advance(token_id)

    def is_complete(self) -> bool:
        """Finished when the choice is finished."""
        return self.choice.is_complete()

    def value(self) -> bool:
        """' true' -> True, 'false' -> False."""
        return self.choice.value().strip() == "true"
