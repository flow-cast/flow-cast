"""Domain exceptions; the API layer maps these to HTTP errors."""


class FlowCastError(Exception):
    """Base class for all FLOW_Cast errors."""


class DataValidationError(FlowCastError):
    """Input data is missing columns or contains invalid values."""


class UserNotFoundError(FlowCastError):
    """Requested user_id has no data."""


class ModelNotFoundError(FlowCastError):
    """A trained model artifact is required but missing."""


class ConfigError(FlowCastError):
    """A configuration file is missing or malformed."""
