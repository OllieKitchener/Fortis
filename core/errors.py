"""Errors shared between the engine and the analysis pipeline."""


class GenerationTruncated(RuntimeError):
    """A JSON-mode completion hit its output-token limit and was cut off."""

    def __init__(self, partial: str, limit: int):
        super().__init__(f"The reply was cut off at the {limit}-token output limit.")
        self.partial = partial
        self.limit = limit
