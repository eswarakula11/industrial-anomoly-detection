"""Cross-database UUID type.

Works with both SQLite (stores as VARCHAR(36)) and PostgreSQL (native UUID).
"""

import uuid
from sqlalchemy import types


class GUID(types.TypeDecorator):
    """Platform-independent GUID type.
    - PostgreSQL → native UUID
    - SQLite / other → VARCHAR(36)
    """

    impl = types.String(36)
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import UUID
            return dialect.type_descriptor(UUID(as_uuid=True))
        return dialect.type_descriptor(types.String(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return str(value)
        return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return uuid.UUID(str(value))


def new_uuid():
    """Generate a new UUID4 as a string (for default values)."""
    return str(uuid.uuid4())
