"""Local Q8_0 teacher and main-model interface to the pinned llama.cpp helper."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile

import numpy as np


REPO = "ggml-org/TML-d24-varloop-research-GGUF"
REVISION = "7af7f5e17b57395455bd8a37d8cfefa98824ca6e"
MAIN_MODEL = "TML-d24-varloop-research-Q8_0.gguf"
SIZE = 27820099264
SHA256 = "8f9b322614b7c8f528fd8a848515474cd3e10a22e157771fa981b7c70dc751fb"
WIDTH = 2304


def verify_weights(path):
    path = Path(path)
    if path.stat().st_size != SIZE:
        raise ValueError("Expected the complete VarLoop Q8_0 text GGUF")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Wrong VarLoop Q8_0 digest")


@dataclass(frozen=True)
class Site:
    layer: int = 17
    visit: int = 3  # one-based pass
    passes: int = 3

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.layer, self.visit, self.passes))
                or self.layer not in (11, 17) or not 1 <= self.visit <= self.passes <= 5):
            raise ValueError("Expected layer 11 or 17, with 1 <= visit <= passes <= 5")


@dataclass(frozen=True)
class Capture:
    ids: np.ndarray
    states: np.ndarray
    logits: np.ndarray


class VarLoop:
    """One serial worker, one site, fresh context per request. No generation or sampling."""

    def __init__(self, binary, weights=MAIN_MODEL, *, site=Site(), gpu_layers=0, ctx=512, timeout=300):
        if type(gpu_layers) is not int or gpu_layers < 0 or type(ctx) is not int or not 0 < ctx <= 8192:
            raise ValueError("Invalid runtime limits")
        if timeout <= 0 or not np.isfinite(timeout) or sys.byteorder != "little":
            raise ValueError("Expected a finite timeout and little-endian host")
        self.binary, self.weights = Path(binary).resolve(), Path(weights).resolve()
        self.site, self.gpu_layers, self.ctx, self.timeout = site, gpu_layers, ctx, timeout
        self.proc = None

    def __enter__(self):
        if self.proc is not None:
            raise RuntimeError("Worker already open")
        verify_weights(self.weights)
        self.tmp = tempfile.TemporaryDirectory(prefix="hippo-q8-")
        self.path = Path(self.tmp.name)
        try:
            self.proc = subprocess.Popen(
                [str(self.binary), "--model", str(self.weights), "--serve", str(self.path),
                 "--passes", str(self.site.passes), "--pass", str(self.site.visit),
                 "--layer", str(self.site.layer), "--ctx", str(self.ctx),
                 "--gpu-layers", str(self.gpu_layers)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except BaseException:
            self.tmp.cleanup()
            raise
        return self

    def __exit__(self, *exc):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
        finally:
            self.tmp.cleanup()

    def capture(self, source, *, delta=None, baseline=False, tokenize_only=False):
        """Source is either a text string or a previously returned vector of token IDs."""
        if self.proc is None:
            raise RuntimeError("Use VarLoop as a context manager")
        base = self.path
        for name in ("text.txt", "ids.i32", "states.f32", "logits.f32", "delta.f32"):
            (base / name).unlink(missing_ok=True)
        if isinstance(source, str):
            if baseline or delta is not None or not source.strip() or "\x00" in source:
                raise ValueError("Use exact token IDs for intervention and nonempty text for capture")
            (base / "text.txt").write_text(source, encoding="utf-8")
            cmd = b"tokenize\n" if tokenize_only else b"text\n"
        else:
            if tokenize_only:
                raise ValueError("Tokenization requires text")
            ids = np.asarray(source)
            if (ids.ndim != 1 or not 0 < ids.size <= self.ctx or ids.dtype.kind not in 'iu'
                    or ids.min() < 0 or ids.max() > np.iinfo(np.int32).max):
                raise ValueError("Invalid token IDs or length")
            ids.astype("<i4").tofile(base / "ids.i32")
            cmd = b"baseline\n" if baseline else b"tokens\n"
            if delta is not None:
                delta = np.asarray(delta, dtype="<f4")
                if baseline or delta.shape != (ids.size, WIDTH) or not np.isfinite(delta).all():
                    raise ValueError("Residual must be finite [tokens, 2304]")
                delta.tofile(base / "delta.f32")
                cmd = b"inject\n"
        try:
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            with selectors.DefaultSelector() as ready:
                ready.register(self.proc.stdout, selectors.EVENT_READ)
                if not ready.select(self.timeout):
                    raise TimeoutError("VarLoop request timed out")
                if self.proc.stdout.readline(4) != b"ok\n":
                    raise RuntimeError("VarLoop failed to acknowledge capture")
            ids = np.fromfile(base / "ids.i32", "<i4")
            if tokenize_only:
                if (not 0 < ids.size <= self.ctx or ids.min() < 0
                        or (base / "ids.i32").stat().st_size != ids.nbytes):
                    raise ValueError("Invalid tokenizer output")
                return ids
            states = None if baseline else np.fromfile(base / "states.f32", "<f4")
            logits = np.fromfile(base / "logits.f32", "<f4")
            if (not 0 < ids.size <= self.ctx or (not baseline and states.size != ids.size * WIDTH)
                    or not (0 <= ids.min() <= ids.max() < logits.size)
                    or (not baseline and not np.isfinite(states).all()) or not np.isfinite(logits).all()
                    or any(path.stat().st_size % 4 for path in base.glob("*.?32"))):
                raise ValueError("Missing, malformed or nonfinite capture")
            if baseline:
                return logits
            return Capture(ids, states.reshape(-1, WIDTH), logits)
        except BaseException:
            self.__exit__()
            raise

    def check_noop(self, text):
        """A zero addition must leave identical IDs, capture and final logits."""
        x = self.capture(text)
        baseline = self.capture(x.ids, baseline=True)
        if not np.array_equal(x.logits, baseline):
            raise ValueError("Capture changed baseline logits")
        y = self.capture(x.ids, delta=np.zeros_like(x.states))
        if not np.array_equal(x.states, y.states) or not np.array_equal(x.logits, y.logits):
            raise ValueError("Zero-residual parity failed")
        return x

    def check_site(self, text):
        """Reject a disconnected tap even if zero-delta parity passes."""
        x = self.check_noop(text)
        delta = np.zeros_like(x.states)
        delta[-1, ::2] = 0.1
        y = self.capture(x.ids, delta=delta)
        if not np.array_equal(x.states, y.states) or np.array_equal(x.logits, y.logits):
            raise ValueError("Residual probe changed capture or had no downstream effect")
        return x
