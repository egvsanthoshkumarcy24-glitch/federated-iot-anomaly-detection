"""Secure aggregation: the host learns the SUM of the companies' updates, not any single one.

Every pair of companies derives the same secret mask from an X25519 key exchange. One of the two adds it to its update, the
other subtracts it. What a company sends looks like random numbers, but when all of them are added up every mask cancels:

    A sends  a + m_ab + m_ac        B sends  b - m_ab + m_bc        C sends  c - m_ac - m_bc        sum = a + b + c

Numbers are fixed-point integers modulo 2^64, so masks cancel exactly and hide a value completely. The row count (the
weight in the average) and the before/after AUC are masked inside the same vector, so the host sees only their totals.

It assumes a host that follows the protocol but is curious. NOT covered: a host that hands out false public keys (companies can
compare the fingerprints shown in their portals), companies that share what they know with the host (with all but one of them
it can subtract), and what the sum itself reveals. The host also cannot inspect single updates any more, so the size limit
and the leave-one-out retry of the gate do not work in this mode; only the validation gate on the merged model does.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from . import model as M

MIN_GROUP = 3                 # with two companies, each could subtract its own update and read the other's
SCALE = 2.0 ** 24             # fixed-point precision
EXTRA = 4                     # weight, weight of the reported AUCs, weighted AUC before, weighted AUC after


def load_key(folder: str | Path) -> X25519PrivateKey:
    """This company's private key: created on first use, kept in its own folder, never sent."""
    f = Path(folder) / "secure_key.bin"
    if not f.exists():
        raw = X25519PrivateKey.generate().private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                                        serialization.NoEncryption())
        with open(os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as h:
            h.write(raw)
    return X25519PrivateKey.from_private_bytes(f.read_bytes())


def public_key(key: X25519PrivateKey) -> str:
    return base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()


def valid_public_key(text: str) -> bool:
    try:
        return len(base64.b64decode(text, validate=True)) == 32
    except ValueError:
        return False


def fingerprint(public: str) -> str:
    h = hashlib.sha256(base64.b64decode(public)).hexdigest()[:16]
    return " ".join(h[i:i + 4] for i in range(0, 16, 4))


def context(federation: str, domain: str, round_: int, attempt: int, group: list[dict]) -> bytes:
    """Everything that identifies one masked sum. It enters every mask, so no mask is ever used for two sums."""
    return json.dumps([federation, domain, round_, attempt, sorted((g["company_id"], g["public_key"]) for g in group)]).encode()


def _stream(key: X25519PrivateKey, other: str, ctx: bytes, n: int) -> np.ndarray:
    shared = key.exchange(X25519PublicKey.from_public_bytes(base64.b64decode(other)))
    k = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"fedplatform mask v1" + ctx).derive(shared)
    enc = Cipher(algorithms.ChaCha20(k, b"\0" * 16), mode=None).encryptor()       # fresh key per sum, so a fixed nonce is fine
    return np.frombuffer(enc.update(b"\0" * (8 * n)), dtype="<u8")


def mask(values: np.ndarray, key: X25519PrivateKey, me: str, group: list[dict], ctx: bytes) -> np.ndarray:
    mine = [g for g in group if g["company_id"] == me]
    if len(group) < MIN_GROUP or len({g["public_key"] for g in group}) != len(group):
        raise ValueError(f"secure aggregation needs at least {MIN_GROUP} different companies")
    if len(mine) != 1 or mine[0]["public_key"] != public_key(key):
        raise ValueError("the host lists a different key for this company: nothing was sent")
    if not np.isfinite(values).all() or np.abs(values).max(initial=0) * SCALE * len(group) >= 2.0 ** 62:
        raise ValueError("values are too large for secure aggregation")
    out = np.rint(values * SCALE).astype(np.int64).astype(np.uint64)
    for g in group:
        if g["company_id"] != me:
            s = _stream(key, g["public_key"], ctx, len(values))
            out = out + s if me < g["company_id"] else out - s          # wraps around modulo 2^64
    return out


def pack_update(delta: M.Weights, rows: int, cap: int, clip: float, before: float | None, after: float | None) -> np.ndarray:
    """One vector: the weighted update, then the weight and the weighted scores. The host cannot check single updates in this
    mode, so the size clip and the row cap are applied here."""
    n, w = M.norm(delta), float(min(rows, cap))
    f = w * min(1.0, clip / n if n > 0 else 1.0)
    has = before is not None and after is not None
    flat = np.concatenate([delta[k].astype(np.float64).ravel() for k in sorted(delta)]) * f
    return np.concatenate([flat, [w, w * has, w * (before if has else 0), w * (after if has else 0)]])


def unpack_sum(parts: list[np.ndarray], shapes: dict[str, tuple]) -> dict:
    """Add the masked vectors of the WHOLE group and read the weighted average out of the sum."""
    total = np.zeros_like(parts[0])
    for p in parts:
        total = total + p
    v = total.astype(np.int64).astype(np.float64) / SCALE
    w, wm, b, a = v[-EXTRA:]
    if not w > 0:
        raise ValueError("the masks did not cancel or the total weight is not positive")
    out, at = {}, 0
    for k in sorted(shapes):
        n = int(np.prod(shapes[k]))
        out[k] = (v[at:at + n] / w).reshape(shapes[k]).astype(np.float32)
        at += n
    return {"delta": out, "rows": int(round(w)), "auc_before": b / wm if wm > 0 else None, "auc_after": a / wm if wm > 0 else None}


def encode(v: np.ndarray) -> str:
    return base64.b64encode(v.astype("<u8").tobytes()).decode()


def decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s, validate=True), dtype="<u8").astype(np.uint64)
