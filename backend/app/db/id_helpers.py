"""ID helper utilities for cross-database UUID/string compatibility.

The GUID TypeDecorator stores UUIDs as VARCHAR(36) strings in SQLite and native UUID in
PostgreSQL. All DB filter queries MUST use the string form of the ID — never a uuid.UUID object.

Usage:
    from app.db.id_helpers import validate_id, to_str

    ds_id = validate_id(dataset_id)   # raises NotFoundError if invalid format
    rows = db.query(Dataset).filter(Dataset.id == ds_id).all()
"""

import uuid as _uuid
from app.core.errors import NotFoundError


def validate_id(id_str: str, label: str = "ID") -> str:
    """Validate a UUID string and return it as a normalised lowercase string.

    Raises NotFoundError if the string is not a valid UUID format.
    Always returns a str suitable for comparing against GUID columns.
    """
    try:
        return str(_uuid.UUID(str(id_str)))
    except (ValueError, AttributeError):
        raise NotFoundError(f"Invalid {label} format: {id_str!r}")


def to_str(value) -> str | None:
    """Convert any UUID / string / None to a normalised UUID string or None."""
    if value is None:
        return None
    try:
        return str(_uuid.UUID(str(value)))
    except (ValueError, AttributeError):
        return None
