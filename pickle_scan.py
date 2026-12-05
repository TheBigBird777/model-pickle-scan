#!/usr/bin/env python3
"""model-pickle-scan: find code-execution payloads in pickle-based ML model files
without ever loading them.

Reads raw pickles (.pkl, legacy .pt/.bin), PyTorch zip checkpoints (.pt, .pth, .ckpt),
NumPy .npy and .npz files. It walks the pickle opcodes with a small symbolic stack
machine, resolves every import the file would perform, and classifies each one:

    safe        on a short allowlist of data-only constructors
    unknown     not on the allowlist: a human should look
    dangerous   a known code-execution, process, file or network primitive

A file is CLEAN only when every import is on the allowlist. Standard library only.
This module never calls pickle.load, never imports what the file names, and never
executes anything from the file.
"""
import argparse
import ast
import io
import json
import os
import pickletools
import re
import struct
import sys
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field, asdict

__version__ = "1.0.0"

SAFE, UNKNOWN, DANGEROUS = "safe", "unknown", "dangerous"
CLEAN, REVIEW, DANGER, ERROR = "CLEAN", "REVIEW", "DANGEROUS", "ERROR"
EXIT_CODES = {CLEAN: 0, DANGER: 1, REVIEW: 2, ERROR: 3}

_TORCH_STORAGES = {p + "Storage" for p in (
    "Long Float Half Double BFloat16 Bool Char Short Int Byte ComplexFloat ComplexDouble "
    "QInt8 QUInt8 QInt32 QUInt4x2 QUInt2x4").split()}
_TORCH_TENSORS = {p + "Tensor" for p in "Float Double Half BFloat16 Byte Char Short Int Long Bool".split()}
_TORCH_DTYPES = set(
    "float16 float32 float64 bfloat16 complex32 complex64 complex128 int8 int16 int32 int64 "
    "uint8 uint16 uint32 uint64 bool qint8 quint8 qint32 quint4x2 quint2x4".split())
_TORCH_QSCHEMES = {"per_tensor_affine", "per_tensor_symmetric", "per_channel_affine",
                   "per_channel_symmetric", "per_channel_affine_float_qparams"}
_BUILTIN_TYPES = set("set frozenset dict list tuple int float bool bytes bytearray complex slice range str object".split())

# The allowlist: exact module and exact name. Everything here only builds data.
# The torch entries mirror PyTorch's own weights_only allowlist (torch/_weights_only_unpickler.py).
ALLOWED = {
    "builtins": _BUILTIN_TYPES,
    "__builtin__": _BUILTIN_TYPES | {"xrange", "long", "unicode"},      # Python 2 names for range, int, str
    "collections": {"OrderedDict", "defaultdict", "deque", "Counter"},
    "copyreg": {"_reconstructor"},
    "copy_reg": {"_reconstructor"},
    "_codecs": {"encode"},
    "datetime": {"datetime", "date", "time", "timedelta", "timezone"},
    "decimal": {"Decimal"},
    "fractions": {"Fraction"},
    "argparse": {"Namespace"},
    "numpy": {"ndarray", "dtype"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy.core.numeric": {"_frombuffer"},
    "numpy._core.numeric": {"_frombuffer"},
    "torch": {"Size", "Tensor", "device"} | _TORCH_STORAGES | _TORCH_TENSORS | _TORCH_DTYPES | _TORCH_QSCHEMES,
    "torch.storage": {"TypedStorage", "UntypedStorage"},
    "torch.nn.parameter": {"Parameter"},
    "torch.serialization": {"_get_layout"},
    "torch._tensor": {"_rebuild_from_type_v2"},
    "torch._utils": {
        "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter",
        "_rebuild_parameter_with_state", "_rebuild_qtensor", "_rebuild_sparse_tensor",
        "_rebuild_meta_tensor_no_storage", "_rebuild_wrapper_subclass",
        "_rebuild_device_tensor_from_numpy", "_rebuild_device_tensor_from_cpu_tensor"},
}

# Known-bad module roots. This list only decides the label (dangerous instead of unknown).
# It is not what keeps a file from being called clean; the allowlist does that.
DANGEROUS_ROOTS = set("""
    os posix nt subprocess sys shutil socket ssl pty runpy importlib imp zipimport pkgutil
    ctypes _ctypes code codeop pdb bdb trace timeit profile cProfile pydoc doctest
    webbrowser pip ensurepip venv distutils setuptools http httplib urllib urllib2
    requests aiohttp ftplib smtplib imaplib telnetlib asyncio commands popen2 platform
    pickle _pickle cPickle dill cloudpickle marshal shelve types functools operator
    _operator multiprocessing idlelib lib2to3 test uuid logging io _io tempfile
    linecache fileinput site inspect compileall py_compile tarfile zipfile
    builtins __builtin__ _osx_support _aix_support _pyrepl
""".split())
DANGEROUS_PREFIXES = (
    "torch.hub", "torch.jit", "torch._dynamo", "torch._inductor", "torch.fx", "torch.utils",
    "torch.serialization", "torch.distributed", "torch.multiprocessing",
    "numpy.testing", "numpy.f2py", "numpy.distutils", "numpy.lib", "numpy.ctypeslib",
)
DANGEROUS_EXACT = {
    ("torch", "load"), ("torch", "save"), ("torch.storage", "_load_from_bytes"),
    ("numpy", "load"), ("numpy", "save"), ("numpy", "fromfile"), ("numpy", "memmap"),
}

_PICKLE_SUFFIXES = (".pkl", ".pickle", ".pck", ".pk", ".p", ".joblib")
_MODEL_SUFFIXES = _PICKLE_SUFFIXES + (".pt", ".pth", ".ckpt", ".bin", ".npy", ".npz", ".model", ".dat", ".data")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_STRING_OPS = {"UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING"}
_MARK, _UNK, _VAL = object(), object(), object()
_DESCRIPTOR_SIZES = (0, 12, 16, 20, 24)   # optional data descriptor after a member's bytes
MEMBER_CAP = 256 * 1024 * 1024        # largest archive member read into memory for scanning
MAX_DEPTH = 3                         # archives inside archives


def classify(module, name, allow=()):
    """Return (level, reason) for one import."""
    if name in ALLOWED.get(module, ()) or f"{module}.{name}" in allow:
        return SAFE, "on the allowlist"
    if module == "numpy.dtypes" and re.fullmatch(r"[A-Z][A-Za-z0-9]*DType", name):
        return SAFE, "NumPy dtype class"
    parts = name.split(".")
    if any(p.startswith("__") for p in parts):
        return DANGEROUS, "reaches a dunder attribute"
    root = module.split(".")[0]
    if root in DANGEROUS_ROOTS:
        if root in ("builtins", "__builtin__"):
            return DANGEROUS, "builtin that is not a plain data type"
        return DANGEROUS, f"module '{root}' gives code execution, process, file or network access"
    if (module, name) in DANGEROUS_EXACT or any(module == p or module.startswith(p + ".") for p in DANGEROUS_PREFIXES):
        return DANGEROUS, "known loader or code-execution gadget"
    if len(parts) > 1 and module in ALLOWED:
        return DANGEROUS, "attribute walk from an allowlisted module"
    return UNKNOWN, "not on the allowlist"


@dataclass
class Finding:
    module: str
    name: str
    level: str
    reason: str
    where: str
    offset: int
    count: int = 1
    called: bool = False


@dataclass
class Report:
    path: str
    kind: str = "unknown"
    verdict: str = CLEAN
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    pickles_scanned: int = 0
    _flags: set = field(default_factory=set, repr=False)

    def _finish(self):
        levels = {f.level for f in self.findings}
        if DANGEROUS in levels or "danger" in self._flags:
            self.verdict = DANGER
        elif "error" in self._flags:
            self.verdict = ERROR
        elif UNKNOWN in levels or "review" in self._flags:
            self.verdict = REVIEW
        else:
            self.verdict = CLEAN
        order = {DANGEROUS: 0, UNKNOWN: 1, SAFE: 2}
        self.findings.sort(key=lambda f: (order[f.level], f.where, f.offset))
        return self

    def to_dict(self):
        d = asdict(self)
        d.pop("_flags")
        return d


class _Break(Exception):
    """The real unpickler would raise here, so nothing after this point can run."""


class _Stream:
    """Symbolic run of one pickle stream. Tracks strings, the memo and global references.

    Stack entries are: a str (a string constant from the file), a Finding (an imported
    global), _VAL (some other constant: not a string, not callable), _UNK (a value only
    known at load time, such as the result of a call), or _MARK.
    """

    def __init__(self, rep, where, allow, shape_filter):
        self.rep, self.where, self.allow, self.shape_filter = rep, where, allow, shape_filter
        self.stack, self.memo, self.found, self.ops = [], {}, {}, 0
        self.unresolved = []

    def top(self):
        if not self.stack or self.stack[-1] is _MARK:
            raise _Break("stack underflow")
        return self.stack[-1]

    def pop(self):
        self.top()
        return self.stack.pop()

    def pop_to_mark(self):
        items = []
        while self.stack and self.stack[-1] is not _MARK:
            items.append(self.stack.pop())
        if not self.stack:
            raise _Break("no MARK on the stack")
        self.stack.pop()
        return items[::-1]

    def record(self, module, name, pos):
        if self.shape_filter and not (_IDENT.match(module) and _IDENT.match(name)):
            raise _Break("import of something that is not a dotted name")
        key = (module, name)
        f = self.found.get(key)
        if f is None:
            level, reason = classify(module, name, self.allow)
            f = self.found[key] = Finding(module, name, level, reason, self.where, pos, 0)
        f.count += 1
        return f

    @staticmethod
    def call(target):
        if isinstance(target, Finding):
            target.called = True

    def step(self, op, arg, pos):
        self.ops += 1
        name, stack = op.name, self.stack
        if name == "GLOBAL":
            module, _, attr = arg.partition(" ")
            stack.append(self.record(module, attr, pos))
        elif name == "INST":
            module, _, attr = arg.partition(" ")
            self.pop_to_mark()
            self.call(self.record(module, attr, pos))
            stack.append(_UNK)
        elif name == "STACK_GLOBAL":
            attr, module = self.pop(), self.pop()
            if isinstance(module, str) and isinstance(attr, str):
                stack.append(self.record(module, attr, pos))
            elif module is _UNK or attr is _UNK:
                self.unresolved.append(pos)
                stack.append(_UNK)
            else:
                raise _Break("STACK_GLOBAL needs two strings")
        elif name == "REDUCE" or name == "NEWOBJ":
            self.pop()
            self.call(self.pop())
            stack.append(_UNK)
        elif name == "NEWOBJ_EX":
            self.pop(), self.pop()
            self.call(self.pop())
            stack.append(_UNK)
        elif name == "OBJ":
            items = self.pop_to_mark()
            if not items:
                raise _Break("OBJ with nothing to call")
            self.call(items[0])
            stack.append(_UNK)
        elif name == "BUILD":
            self.pop()
            self.top()
        elif name == "PERSID":
            stack.append(_UNK)
        elif name == "BINPERSID":
            self.pop()
            stack.append(_UNK)
        elif name in ("EXT1", "EXT2", "EXT4"):
            if self.shape_filter:
                raise _Break("extension code in trailing data")
            stack.append(self.record("copyreg._extension_registry", f"code_{arg}", pos))
        elif name in _STRING_OPS:
            stack.append(arg if isinstance(arg, str) else _VAL)
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            self.memo[arg] = self.top()
        elif name == "MEMOIZE":
            self.memo[len(self.memo)] = self.top()
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            if arg not in self.memo:
                raise _Break("memo slot was never written")
            stack.append(self.memo[arg])
        elif name == "DUP":
            stack.append(self.top())
        elif name == "POP":
            if stack and stack[-1] is _MARK:
                stack.pop()
            else:
                self.pop()
        elif name == "STOP":
            self.pop()
        else:                                   # every other opcode: apply its documented stack effect
            for obj in reversed(op.stack_before):
                if obj is pickletools.stackslice:
                    while stack and stack[-1] is not _MARK:
                        stack.pop()
                    if not stack:
                        raise _Break("no MARK on the stack")
                elif obj is pickletools.markobject:
                    stack.pop()
                else:
                    self.pop()
            for obj in op.stack_after:
                stack.append(_MARK if obj is pickletools.markobject else _VAL)

    def run(self, f):
        """Return None when the stream ends with STOP, else the error text."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")     # pickletools warns about odd escapes in junk input
                for op, arg, pos in pickletools.genops(f):
                    self.step(op, arg, pos)
            return None
        except Exception as e:                  # malformed or truncated: keep what was seen so far
            return f"{type(e).__name__}: {e}"

    def commit(self):
        rep = self.rep
        for f in self.found.values():
            rep.findings.append(f)
        for pos in self.unresolved:
            rep.findings.append(Finding("?", "?", DANGEROUS, "STACK_GLOBAL with a module or name built at load time: "
                                        "the import cannot be resolved without running the file", self.where, pos))


def _scan_pickle(f, size, rep, where, allow, required=True):
    """Scan every pickle stream in f from its current position. Returns False if nothing parsed."""
    index = 0
    while True:
        start = f.tell()
        head = f.read(2)
        f.seek(start)
        if not head:
            break
        first = index == 0
        s = _Stream(rep, where if first else f"{where} (stream {index + 1} at byte {start})", allow, shape_filter=not first)
        err = s.run(f)
        if first and s.ops == 0 and err:
            if required:
                rep._flags.add("error")
                rep.notes.append(f"{where}: not a pickle ({err})")
            return False
        if err is None:
            s.commit()
            rep.pickles_scanned += 1
            index += 1
            continue
        if first or s.found or s.unresolved:
            s.commit()
            rep.pickles_scanned += 1
            rep._flags.add("review")
            rep.notes.append(f"{s.where}: pickle is malformed or truncated ({err}). Anything before the break "
                             f"would still run on load.")
        else:
            rep.notes.append(f"{where}: {size - start:,} trailing bytes after the last pickle are not a pickle (raw data).")
        break
    return True


def _descr_has_object(descr):
    if isinstance(descr, str):
        return "O" in descr
    if isinstance(descr, (list, tuple)):
        return any(_descr_has_object(item) for item in descr)
    return False


def _scan_npy(f, size, rep, where, allow):
    f.read(6)
    version = f.read(2)
    if len(version) < 2 or version[0] not in (1, 2, 3):
        rep._flags.add("error")
        rep.notes.append(f"{where}: unsupported NumPy format version")
        return
    raw = f.read(2 if version[0] == 1 else 4)
    hlen = int.from_bytes(raw, "little")
    if len(raw) not in (2, 4) or hlen > 65536:
        rep._flags.add("error")
        rep.notes.append(f"{where}: NumPy header is missing or too large")
        return
    try:
        header = ast.literal_eval(f.read(hlen).decode("utf-8" if version[0] == 3 else "latin-1"))
        descr = header["descr"]
    except Exception as e:
        rep._flags.add("error")
        rep.notes.append(f"{where}: cannot read NumPy header ({type(e).__name__})")
        return
    if _descr_has_object(descr):
        rep.notes.append(f"{where}: NumPy object array. The array body is a pickle (numpy.load needs allow_pickle=True).")
        _scan_pickle(f, size, rep, where, allow)
    else:
        rep.notes.append(f"{where}: NumPy array of plain numbers (dtype {descr!r}). No pickle inside.")


def _unlisted_bytes(zf, raw):
    """Count bytes in front of the central directory that no directory entry accounts for.

    Readers disagree about broken archives: one trusts the directory at the end, another
    walks the local headers from the start. Bytes the directory does not list could be a
    member this scan never saw, so they are reported instead of ignored.
    """
    pos = unlisted = 0
    for info in sorted(zf.infolist(), key=lambda i: i.header_offset):
        raw.seek(info.header_offset)
        header = raw.read(30)
        if len(header) < 30 or header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile("a directory entry does not point at a file header")
        gap = info.header_offset - pos
        if gap < 0:
            raise zipfile.BadZipFile("archive members overlap")
        if gap not in _DESCRIPTOR_SIZES:
            unlisted += gap
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        pos = info.header_offset + 30 + name_len + extra_len + info.compress_size
    gap = zf.start_dir - pos
    if gap < 0:
        raise zipfile.BadZipFile("archive members overlap the directory")
    return unlisted + (0 if gap in _DESCRIPTOR_SIZES else gap)


def _raw_member(raw, info):
    """Read a member's bytes straight from its local header, ignoring flags and checksums."""
    if raw is None:
        return None
    raw.seek(info.header_offset)
    header = raw.read(30)
    if len(header) < 30 or header[:4] != b"PK\x03\x04":
        return None
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    raw.seek(info.header_offset + 30 + name_len + extra_len)
    data = raw.read(min(info.compress_size, MEMBER_CAP))
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompressobj(-15).decompress(data, MEMBER_CAP)
    return data if info.compress_type == zipfile.ZIP_STORED else None


def _scan_zip(zf, rep, where, allow, depth, raw=None):
    if raw is not None:
        unlisted = _unlisted_bytes(zf, raw)
        if unlisted:
            rep._flags.add("error")
            rep.notes.append(f"{where or rep.path}: {unlisted:,} bytes of this archive are not listed in its directory. "
                             f"Another zip reader could find files there that this scan did not see.")
    names = set(zf.namelist())
    torch_prefixes = {n[:-len("data.pkl")] for n in names if n.endswith("/data.pkl") or n == "data.pkl"}
    if torch_prefixes and rep.kind == "zip archive":
        rep.kind = "PyTorch zip checkpoint"
    skipped = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if any(re.fullmatch(re.escape(p) + r"data/\d+", name) for p in torch_prefixes):
            skipped += 1                        # raw tensor bytes; torch.load never unpickles these
            continue
        inner = f"{where}:{name}" if where else name
        try:
            with zf.open(info) as m:
                head = m.read(8)
                is_npy, is_zip = head[:6] == b"\x93NUMPY", head[:4] == b"PK\x03\x04"
                is_pickle = (len(head) >= 2 and head[0] == 0x80 and head[1] <= 5) or name.lower().endswith(_PICKLE_SUFFIXES)
                if not (is_npy or is_zip or is_pickle):
                    continue                    # not a pickle by content or by name
                if is_npy:                      # streamed: only the header is needed for plain arrays
                    m.seek(0)
                    _scan_blob(m, info.file_size, rep, inner, allow, depth + 1)
                elif info.file_size > MEMBER_CAP:
                    rep._flags.add("review")
                    rep.notes.append(f"{inner}: {info.file_size:,} bytes is over the scan limit. Not scanned.")
                else:
                    data = m.read(MEMBER_CAP + 1 - len(head))
                    _scan_blob(io.BytesIO(head + data), len(head) + len(data), rep, inner, allow, depth + 1)
        except Exception as e:                  # flagged encrypted, bad checksum, name mismatch, ...
            why = f"{type(e).__name__}: {e}"
            try:                                # read it the way a forgiving loader would
                data = _raw_member(raw, info)
            except Exception:
                data = None
            if data is None:
                rep._flags.add("error")
                rep.notes.append(f"{inner}: archive member could not be read ({why})")
            else:
                rep._flags.add("review")
                rep.notes.append(f"{inner}: the zip module refused this member ({why}). Its bytes were read "
                                 f"directly and scanned, because a less strict loader would do the same.")
                _scan_blob(io.BytesIO(data), len(data), rep, inner, allow, depth + 1)
    if skipped:
        rep.notes.append(f"{where or rep.path}: {skipped} tensor data file(s) skipped (raw bytes, never unpickled).")


def _scan_blob(f, size, rep, where, allow, depth=0):
    """Work out what f holds from its first bytes (never from its name) and scan it."""
    head = f.read(16)
    f.seek(0)
    top = depth == 0
    if head[:4] == b"PK\x03\x04" or head[:4] == b"PK\x05\x06":
        if top:
            rep.kind = "zip archive"
        if depth > MAX_DEPTH:
            rep._flags.add("review")
            rep.notes.append(f"{where}: archive nesting is deeper than {MAX_DEPTH}. Not scanned.")
            return
        try:
            with zipfile.ZipFile(f) as zf:
                _scan_zip(zf, rep, "" if top else where, allow, depth, raw=f)
        except Exception as e:                  # an archive we cannot read is a failure, never a pass
            rep._flags.add("error")
            rep.notes.append(f"{where}: zip archive could not be read ({type(e).__name__}: {e})")
    elif head[:6] == b"\x93NUMPY":
        if top:
            rep.kind = "NumPy .npy file"
        _scan_npy(f, size, rep, where, allow)
    else:
        # A magic number alone never earns a pass: bytes that look like GGUF or safetensors
        # can still be a working pickle. So read the file as a pickle first, and only call it
        # a non-pickle format if that reading performs no import at all.
        other = None
        if top and head[:4] == b"GGUF":
            other = "GGUF"
        elif top and len(head) >= 10 and head[8:9] == b"{" and int.from_bytes(head[:8], "little") < 100_000_000:
            other = "safetensors"
        if top:
            rep.kind = "pickle"
        before = (len(rep.findings), set(rep._flags), len(rep.notes), rep.pickles_scanned)
        parsed = _scan_pickle(f, size, rep, where, allow, required=other is None)
        if other and len(rep.findings) == before[0]:
            rep._flags, rep.pickles_scanned = before[1], before[3]
            del rep.notes[before[2]:]
            rep.kind = other
            rep.notes.append(f"{where}: {other} file. Read as a pickle it imports nothing, and the format itself does not use pickle.")
            return
        if top and parsed:
            f.seek(0)
            try:
                polyglot = zipfile.is_zipfile(f)
            except Exception:
                polyglot = False
            if polyglot:                        # a pickle with a zip glued on: loaders disagree, so scan both
                rep.kind = "pickle with an embedded zip archive"
                rep._flags.add("review")
                rep.notes.append(f"{where}: also readable as a zip archive. Both readings were scanned.")
                try:
                    f.seek(0)
                    with zipfile.ZipFile(f) as zf:
                        _scan_zip(zf, rep, where + " (as zip)", allow, depth, raw=None)
                except Exception as e:
                    rep._flags.add("error")
                    rep.notes.append(f"{where}: embedded zip could not be read ({type(e).__name__}: {e})")


def scan_bytes(data, name="<bytes>", allow=()):
    """Scan a bytes object. Returns a Report."""
    rep = Report(name)
    if not data:
        rep._flags.add("error")
        rep.notes.append(f"{name}: empty file")
    else:
        _scan_blob(io.BytesIO(data), len(data), rep, name, frozenset(allow))
    return rep._finish()


def scan_file(path, allow=()):
    """Scan one file on disk without reading it all into memory. Returns a Report."""
    rep = Report(path)
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size == 0:
                rep._flags.add("error")
                rep.notes.append(f"{path}: empty file")
            else:
                _scan_blob(f, size, rep, path, frozenset(allow))
    except OSError as e:
        rep._flags.add("error")
        rep.notes.append(f"{path}: cannot read ({e.strerror or e})")
    return rep._finish()


def _expand(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for fn in sorted(files):
                    if fn.lower().endswith(_MODEL_SUFFIXES):
                        yield os.path.join(root, fn)
        else:
            yield p


def format_report(rep, verbose=False):
    lines = [f"{rep.path}: {rep.verdict}  [{rep.kind}, {rep.pickles_scanned} pickle stream(s) scanned]"]
    for f in rep.findings:
        if f.level == SAFE and not verbose:
            continue
        target = f"{f.module}.{f.name}" if f.module != "?" else "(unresolved import)"
        how = "imported and called" if f.called else "imported"
        lines.append(f"  {f.level.upper():9} {target}  [{how}, {f.count}x, {f.where} at byte {f.offset}]")
        lines.append(f"            {f.reason}")
    safe = sum(1 for f in rep.findings if f.level == SAFE)
    if safe and not verbose:
        lines.append(f"  {safe} allowlisted import(s) not shown (use -v)")
    lines += [f"  note: {n}" for n in rep.notes]
    return "\n".join(lines)


def overall(reports):
    verdicts = {r.verdict for r in reports}
    for v in (DANGER, ERROR, REVIEW):
        if v in verdicts:
            return v
    return CLEAN


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(64, f"{self.prog}: error: {message}\n")


def main(argv=None):
    p = _Parser(prog="pickle_scan.py", description="Scan pickle-based model files for code-execution payloads without loading them.",
                epilog="Exit codes: 0 clean, 1 dangerous, 2 needs review, 3 could not scan, 64 usage error.")
    p.add_argument("paths", nargs="*", help="files or folders (folders are searched for model file extensions)")
    p.add_argument("--allow", action="append", default=[], metavar="MODULE.NAME",
                   help="treat this exact import as safe, e.g. your own model class (repeatable)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("-v", "--verbose", action="store_true", help="also list allowlisted imports")
    p.add_argument("--list-allowed", action="store_true", help="print the built-in allowlist and exit")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    if a.list_allowed:
        for module in sorted(ALLOWED):
            for name in sorted(ALLOWED[module]):
                print(f"{module}.{name}")
        return 0
    if not a.paths:
        p.error("give at least one file or folder")
    reports = [scan_file(path, a.allow) for path in _expand(a.paths)]
    if not reports:
        p.error("no model files found in the given folder(s)")
    verdict = overall(reports)
    if a.json:
        print(json.dumps({"verdict": verdict, "files": [r.to_dict() for r in reports]}, indent=2))
    else:
        for r in reports:
            print(format_report(r, a.verbose))
        if len(reports) > 1:
            counts = {v: sum(1 for r in reports if r.verdict == v) for v in (CLEAN, REVIEW, DANGER, ERROR)}
            print(f"\n{len(reports)} files: " + ", ".join(f"{n} {v}" for v, n in counts.items() if n) + f". Overall: {verdict}")
    return EXIT_CODES[verdict]


if __name__ == "__main__":
    sys.exit(main())
