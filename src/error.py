class UsageError(BaseException):
    """Represent errors caused by invalid usage or unsupported operations."""
    pass


class Error(BaseException):
    """Represent general application-specific errors."""
    pass


class DataValidation(BaseException):
    """Represent errors encountered during data validation."""
    pass
