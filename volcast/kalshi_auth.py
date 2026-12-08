"""Kalshi request signing.

Kalshi signs ``timestamp_ms + METHOD + path`` and sends three headers:

    KALSHI-ACCESS-KEY
    KALSHI-ACCESS-TIMESTAMP
    KALSHI-ACCESS-SIGNATURE

The path is the full path from the API root, without the query string.
RSA keys use RSA-PSS with SHA-256 (MGF1-SHA-256, salt length equal to the
digest). Ed25519 keys sign the raw message. Kalshi picks the verifier from
the registered public key, so the PEM is what decides the algorithm.

``volcast.kalshi_live.auth_headers`` is the WebSocket caller of this helper.
The trading client is the other. One implementation, so the two cannot drift.
"""

from __future__ import annotations

import base64
import time


def sign_request(
    key_id: str,
    pem: bytes,
    method: str,
    path: str,
    *,
    timestamp_ms: str | None = None,
) -> dict[str, str]:
    """Return the three Kalshi auth headers for one request.

    ``path`` must not contain a query string. Callers strip ``?`` and
    everything after it before signing.
    """
    if not key_id:
        raise ValueError("key_id is required")
    if "?" in path or not path.startswith("/"):
        raise ValueError("sign the path only, starting at / and without a query string")
    ts = timestamp_ms if timestamp_ms is not None else str(time.time_ns() // 1_000_000)
    message = f"{ts}{method.upper()}{path}".encode()
    signature = _sign(pem, message)
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        "KALSHI-ACCESS-TIMESTAMP": ts,
    }


def _sign(pem: bytes, message: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519, padding

    key = serialization.load_pem_private_key(pem, password=None)
    if isinstance(key, ed25519.Ed25519PrivateKey):
        return key.sign(message)
    digest = hashes.SHA256()
    return key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(digest), salt_length=digest.digest_size),
        digest,
    )
