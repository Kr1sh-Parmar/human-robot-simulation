"""Independent keyed streams for exogenous conditions and policy draws."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random

Key = str | int
RNG_ALGORITHM = "sha256-json-python-random-v1"


@dataclass(frozen=True, slots=True)
class KeyedRNG:
    """A stream is derived from a run seed, named domain, and typed keys.

    Calling stream() twice with the same arguments returns a fresh stream
    with identical state. Bind the returned stream locally for several draws
    or add an explicit draw/attempt key. Policy draws should use a different
    domain from disturbance/worker/physics draws. Reproducibility assumes the
    same Python runtime and sampling method; record RNG_ALGORITHM in manifests.
    """

    seed: int

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")

    def derive_seed(self, domain: str, *keys: Key) -> int:
        if type(domain) is not str or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        if any(type(key) not in (str, int) for key in keys):
            raise ValueError("keys must be strings or integers")
        payload = json.dumps(
            [RNG_ALGORITHM, self.seed, domain, list(keys)],
            ensure_ascii=True, separators=(",", ":"), allow_nan=False,
        ).encode("ascii")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def stream(self, domain: str, *keys: Key) -> random.Random:
        return random.Random(self.derive_seed(domain, *keys))
