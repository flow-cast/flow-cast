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


class InvalidRequestError(FlowCastError):
    """Request parameters are outside the supported range."""


class UserDataNotFoundError(FlowCastError):
    """The user exists but required data (history, balance) is missing."""


class InsufficientHistoryError(FlowCastError):
    """Not enough history to build the lagged features."""


class FeatureSchemaError(FlowCastError):
    """The features built at inference differ from the ones used in training."""


class InferenceError(FlowCastError):
    """The model failed to produce a forecast."""
