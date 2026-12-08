"""Timezone rule shared by the risk gate and the DSL timeout."""

from __future__ import annotations

from datetime import datetime, timezone


def ensure_aware(now: datetime) -> datetime:
    """Return ``now`` as UTC.

    A naive timestamp would make the 7-day timeout and the UTC day-roll depend
    on the machine's local zone, so it is rejected rather than assumed.
    """
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return now.astimezone(timezone.utc)
