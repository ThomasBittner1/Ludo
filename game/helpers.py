"""Small shared checks for optional values, numeric vectors, and monotonic time."""

import time

import numpy


def has_value(value):
    return value is not None


def has_no_value(value):
    return value is None


def is_finite_vector(value, length):
    """Return whether value is a numeric vector of the given length with finite entries."""
    valid = False
    if has_value(value):
        try:
            vector = numpy.asarray(value)
            valid = vector.shape == (length,) and bool(numpy.isfinite(vector).all())
        except (TypeError, ValueError):
            valid = False
    return valid


def is_timestamp_recent(timestamp, max_age_seconds):
    """Check a monotonic timestamp's age; a missing timestamp is not recent."""
    return has_value(timestamp) and time.monotonic() - timestamp <= max_age_seconds


def has_timed_out(deadline_timestamp):
    """Check a monotonic deadline; a missing deadline has not timed out."""
    return has_value(deadline_timestamp) and time.monotonic() >= deadline_timestamp
