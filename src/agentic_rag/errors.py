class AgenticRAGError(Exception):
    """Base class for domain errors."""


class ConfigurationError(AgenticRAGError):
    """Missing or invalid configuration (e.g. no API key)."""


class IndexNotReadyError(AgenticRAGError):
    """The vector index is empty; documents must be ingested first."""
