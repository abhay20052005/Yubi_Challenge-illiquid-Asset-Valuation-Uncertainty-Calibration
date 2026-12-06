"""Typed domain errors (mapped to HTTP 422 by the API)."""


class ValuationError(ValueError):
    """Raised for inputs that are syntactically valid but financially invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class DataValidationError(ValueError):
    """Raised when an input dataset violates its schema."""
