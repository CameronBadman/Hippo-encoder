"""Local read-only fingerprint matching. No protected examples are bundled."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_NON_WORD_WS_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """NFKC + casefold + collapse non-word characters to single spaces."""
    norm = unicodedata.normalize("NFKC", str(text)).casefold()
    return _NON_WORD_WS_RE.sub(" ", norm).strip()


def _normalized_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", str(text)).casefold()
    return _TOKEN_RE.findall(norm)


def _blake64_bytes(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _blake64_str(text: str) -> int:
    return _blake64_bytes(text.encode("utf-8"))


def hash_sg_sha256_bytes(sg: str) -> bytes:
    """Irreversible 32-byte SHA-256 of UTF-8 `source_group` string."""
    return hashlib.sha256(str(sg).encode("utf-8")).digest()


def hash_exact_obs_sha256_bytes(token_ids: Sequence[int]) -> bytes:
    """Irreversible 32-byte SHA-256 of little-endian `int32` observation token bytes."""
    return hashlib.sha256(np.asarray(token_ids, dtype="<i4").tobytes()).digest()


def hash_windows_blake2b8_u64(
    token_ids: Sequence[int],
    window_size: int = 20,
) -> np.ndarray:
    """Hash contiguous `window_size` `<i4` token windows via `blake2b(digest_size=8)`."""
    arr = np.ascontiguousarray(token_ids, dtype="<i4")
    n = len(arr) - int(window_size) + 1
    if window_size <= 0 or n <= 0:
        return np.empty((0,), dtype=np.uint64)
    raw = arr.tobytes()
    mv = memoryview(raw)
    w_bytes = 4 * int(window_size)
    blake2b = hashlib.blake2b
    out = bytearray(n * 8)
    for i in range(n):
        s4 = i * 4
        out[i * 8 : (i + 1) * 8] = blake2b(mv[s4 : s4 + w_bytes], digest_size=8).digest()
    return np.frombuffer(out, dtype="<u8").copy()


def text_window_hashes_u64(text: str, window_size: int = 10) -> np.ndarray:
    """Hash contiguous normalized token windows via `blake2b(digest_size=8)`."""
    toks = _normalized_tokens(text)
    n = len(toks) - int(window_size) + 1
    if window_size <= 0 or n <= 0:
        return np.empty((0,), dtype=np.uint64)
    out = np.empty((n,), dtype=np.uint64)
    for i in range(n):
        out[i] = _blake64_str(" ".join(toks[i : i + window_size]))
    return out


def _sorted_u64_contains(sorted_arr: np.ndarray, queries: np.ndarray) -> bool:
    if len(sorted_arr) == 0 or len(queries) == 0:
        return False
    pos = np.searchsorted(sorted_arr, queries)
    valid = pos < len(sorted_arr)
    if not np.any(valid):
        return False
    return bool(np.any(sorted_arr[pos[valid]] == queries[valid]))


def _sha_matrix_to_frozenset(arr: np.ndarray) -> frozenset[bytes]:
    if arr is None or arr.size == 0:
        return frozenset()
    a = np.asarray(arr, dtype=np.uint8)
    if a.ndim != 2 or a.shape[1] != 32:
        raise ValueError(f"Expected SHA-256 matrix of shape (N, 32), got {a.shape}")
    return frozenset(row.tobytes() for row in a)


@dataclass(frozen=True)
class HoldoutHit:
    """Irreversible hash-only holdout collision report."""

    surface: str
    kind: str


class HoldoutIndex:
    """Read-only irreversible hash-only holdout exclusion index (zero raw text or tokens)."""

    def __init__(
        self,
        *,
        surfaces: Mapping[str, Mapping[str, Any]] | None = None,
        token_window_size: int = 20,
        text_window_size: int = 10,
    ) -> None:
        self.token_window_size = token_window_size
        self.text_window_size = text_window_size
        self._surfaces: dict[str, dict[str, Any]] = {}
        for name, data in (surfaces or {}).items():
            sg_set = frozenset(data.get("sg_sha256", ()))
            ex_tok = frozenset(data.get("exact_obs_sha256", ()))
            ex_txt = frozenset(data.get("exact_text_sha256", ()))
            w_tok = np.asarray(data.get("win20_u64", ()), dtype=np.uint64)
            w_txt = np.asarray(data.get("win10_text_u64", ()), dtype=np.uint64)
            self._surfaces[str(name)] = {
                "sg_sha256": sg_set,
                "exact_obs_sha256": ex_tok,
                "exact_text_sha256": ex_txt,
                "win20_u64": np.unique(w_tok) if w_tok.size else np.empty((0,), dtype=np.uint64),
                "win10_text_u64": np.unique(w_txt) if w_txt.size else np.empty((0,), dtype=np.uint64),
            }

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        token_window_size: int = 20,
        text_window_size: int = 10,
    ) -> HoldoutIndex:
        """Load hash-only arrays matching `holdout_exclusion_index.npz` schema (rejecting symlinks)."""
        src = Path(path)
        if src.is_symlink():
            raise ValueError(f"Refusing symlink holdout index: {src}")
        if not src.is_file():
            raise FileNotFoundError(f"Holdout index not found: {src}")
        with np.load(src, allow_pickle=False) as z:
            surfaces: dict[str, dict[str, Any]] = {}
            for prefix in ("sealed", "heldout"):
                sg_key = f"{prefix}_sg_sha256"
                ex_key = f"{prefix}_exact_obs_sha256"
                win_key = f"{prefix}_win20_u64"
                if sg_key in z or ex_key in z or win_key in z:
                    surfaces[prefix] = {
                        "sg_sha256": _sha_matrix_to_frozenset(z[sg_key]) if sg_key in z else frozenset(),
                        "exact_obs_sha256": _sha_matrix_to_frozenset(z[ex_key]) if ex_key in z else frozenset(),
                        "win20_u64": np.asarray(z[win_key], dtype=np.uint64) if win_key in z else np.empty((0,), dtype=np.uint64),
                    }
        return cls(
            surfaces=surfaces,
            token_window_size=token_window_size,
            text_window_size=text_window_size,
        )

    @classmethod
    def from_hashed_items(
        cls,
        *,
        surface: str = "synthetic_holdout",
        source_groups: Sequence[str] = (),
        token_seqs: Sequence[Sequence[int]] = (),
        texts: Sequence[str] = (),
        token_window_size: int = 20,
        text_window_size: int = 10,
    ) -> HoldoutIndex:
        """Construct an in-memory irreversible hash-only index (discards all raw inputs)."""
        sg_set = {hash_sg_sha256_bytes(sg) for sg in source_groups if sg}
        ex_tok = {hash_exact_obs_sha256_bytes(seq) for seq in token_seqs if len(seq) > 0}
        tok_wins = [hash_windows_blake2b8_u64(seq, token_window_size) for seq in token_seqs if len(seq) >= token_window_size]
        ex_txt = {hashlib.sha256(normalize_text(t).encode("utf-8")).digest() for t in texts if t.strip()}
        txt_wins = [text_window_hashes_u64(t, text_window_size) for t in texts if t.strip()]
        return cls(
            surfaces={
                surface: {
                    "sg_sha256": sg_set,
                    "exact_obs_sha256": ex_tok,
                    "exact_text_sha256": ex_txt,
                    "win20_u64": np.concatenate(tok_wins) if tok_wins else np.empty((0,), dtype=np.uint64),
                    "win10_text_u64": np.concatenate(txt_wins) if txt_wins else np.empty((0,), dtype=np.uint64),
                }
            },
            token_window_size=token_window_size,
            text_window_size=text_window_size,
        )

    def query(
        self,
        *,
        source_group: str | None = None,
        token_ids: Sequence[int] | None = None,
        text: str | None = None,
    ) -> HoldoutHit | None:
        """Check irreversible hashes against all indexed holdout surfaces."""
        sg_digest = hash_sg_sha256_bytes(source_group) if source_group else None
        tok_exact = hash_exact_obs_sha256_bytes(token_ids) if token_ids is not None and len(token_ids) > 0 else None
        tok_win = (
            hash_windows_blake2b8_u64(token_ids, self.token_window_size)
            if token_ids is not None and len(token_ids) >= self.token_window_size
            else np.empty((0,), dtype=np.uint64)
        )
        txt_exact = (
            hashlib.sha256(normalize_text(text).encode("utf-8")).digest()
            if text is not None and text.strip()
            else None
        )
        txt_win = (
            text_window_hashes_u64(text, self.text_window_size)
            if text is not None and text.strip()
            else np.empty((0,), dtype=np.uint64)
        )

        for surface_name in sorted(self._surfaces):
            surf = self._surfaces[surface_name]
            if sg_digest is not None and sg_digest in surf["sg_sha256"]:
                return HoldoutHit(surface=surface_name, kind="source_group")
            if tok_exact is not None and tok_exact in surf["exact_obs_sha256"]:
                return HoldoutHit(surface=surface_name, kind="exact_tokens")
            if _sorted_u64_contains(surf["win20_u64"], tok_win):
                return HoldoutHit(surface=surface_name, kind="win20_tokens")
            if txt_exact is not None and txt_exact in surf["exact_text_sha256"]:
                return HoldoutHit(surface=surface_name, kind="exact_text")
            if _sorted_u64_contains(surf["win10_text_u64"], txt_win):
                return HoldoutHit(surface=surface_name, kind="win10_text")
        return None
