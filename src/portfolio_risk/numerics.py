"""Small shared numerical guards; no clipping or replacement of invalid numbers."""
from contextlib import contextmanager
import numpy as np


@contextmanager
def checked_arithmetic(operation: str):
    """Turn destructive floating-point errors into an informative domain exception."""
    try:
        with np.errstate(over='raise',under='raise',divide='raise',invalid='raise'):
            yield
    except (FloatingPointError,OverflowError) as exc:
        raise ValueError(f'{operation}: numerical overflow/underflow or invalid arithmetic: {exc}') from exc


def require_finite(values, operation: str) -> None:
    if not np.isfinite(np.asarray(values,dtype=float)).all():
        raise ValueError(f'{operation} produced nonfinite values.')
