"""Tests for model-pickle-scan. Standard library only; runs offline.

    python3 -m unittest discover -s tests -v

Every hostile pickle in this file is built as bytes and handed to the scanner.
Nothing here is ever passed to pickle.load. The payload commands are harmless
echo lines in any case.
"""
import builtins
import collections
import contextlib
import datetime
import decimal
import fractions
import io
import json
import os
import pickle
import random
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pickle_scan as ps  # noqa: E402

CMD = b"echo pickle-scan-test"


# ---- builders for hostile pickles (bytes only, never loaded) ----------------

def sbu(text):
    """SHORT_BINUNICODE opcode."""
    raw = text.encode()
    return b"\x8c" + bytes([len(raw)]) + raw


def p0(module, name, arg=CMD):
    """Protocol 0: GLOBAL module name, call it with one string argument."""
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n(S'" + arg + b"'\ntR."


def p4(module, name, arg=CMD):
    """Protocol 4: STACK_GLOBAL from two strings, call it with one string argument."""
    return b"\x80\x04" + sbu(module) + sbu(name) + b"\x93" + sbu(arg.decode()) + b"\x85R."


def npy(descr, body, version=1):
    header = ("{'descr': %r, 'fortran_order': False, 'shape': (3,), }" % (descr,)).encode()
    header += b" " * (-(len(header) + 11) % 64) + b"\n"
    length = struct.pack("<H", len(header)) if version == 1 else struct.pack("<I", len(header))
    return b"\x93NUMPY" + bytes([version, 0]) + length + header + body


def zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


@contextlib.contextmanager
def stub_modules(spec):
    """Temporarily register stand-in modules so pickle.dumps writes real-looking torch globals."""
    made = []
    try:
        for mod, names in spec.items():
            m = types.ModuleType(mod)
            for n in names:
                obj = type(n, (), {"__module__": mod}) if n[0].isupper() else (lambda *a, **k: None)
                obj.__name__ = obj.__qualname__ = n
                obj.__module__ = mod
                setattr(m, n, obj)
            sys.modules[mod] = m
            made.append(mod)
        yield {mod: sys.modules[mod] for mod in made}
    finally:
        for mod in made:
            sys.modules.pop(mod, None)


def fake_torch_state_dict_pickle():
    """A protocol 2 pickle with the same shape as torch.save(state_dict): an OrderedDict of
    _rebuild_tensor_v2 calls whose storages are persistent ids."""
    spec = {"torch._utils": ["_rebuild_tensor_v2"], "torch": ["FloatStorage", "LongStorage"]}
    with stub_modules(spec) as mods:
        rebuild = mods["torch._utils"]._rebuild_tensor_v2
        torch = mods["torch"]

        class Storage:
            def __init__(self, cls, key, n):
                self.pid = ("storage", cls, key, "cpu", n)

        class Tensor:
            def __init__(self, storage, size):
                self.args = (storage, 0, size, (1,) * len(size), False, collections.OrderedDict())

            def __reduce__(self):
                return rebuild, self.args

        class TorchPickler(pickle.Pickler):
            def persistent_id(self, obj):
                return obj.pid if isinstance(obj, Storage) else None

        state = collections.OrderedDict()
        state["layer.weight"] = Tensor(Storage(torch.FloatStorage, "0", 6), (2, 3))
        state["layer.bias"] = Tensor(Storage(torch.FloatStorage, "1", 2), (2,))
        state["steps"] = Tensor(Storage(torch.LongStorage, "2", 1), ())
        state._metadata = collections.OrderedDict({"": {"version": 1}})
        buf = io.BytesIO()
        TorchPickler(buf, protocol=2).dump(state)
        return buf.getvalue()


def levels(report):
    return {(f.module, f.name): f.level for f in report.findings}


class Benign(unittest.TestCase):
    def test_plain_data_all_protocols(self):
        data = {"a": [1, 2.5, None, True, "text", b"bytes", (1, 2)], "b": {"n": {"deep": [[]]}}, 3: -7}
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            r = ps.scan_bytes(pickle.dumps(data, protocol=proto))
            self.assertEqual(r.verdict, ps.CLEAN, (proto, r.notes))
            self.assertEqual(r.pickles_scanned, 1)

    def test_standard_library_containers(self):
        data = [collections.OrderedDict(a=1), collections.defaultdict(list, x=[1]), collections.deque([1, 2]),
                collections.Counter("aab"), datetime.datetime(2026, 12, 4, 23, 0), datetime.date(2026, 1, 1),
                datetime.timedelta(seconds=5), decimal.Decimal("1.5"), fractions.Fraction(1, 3),
                {1, 2}, frozenset({3}), bytearray(b"xy"), complex(1, 2), range(5), slice(1, 2), b"\xff\x00"]
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            r = ps.scan_bytes(pickle.dumps(data, protocol=proto))
            self.assertEqual(r.verdict, ps.CLEAN, (proto, [(f.module, f.name) for f in r.findings if f.level != ps.SAFE]))

    def test_pytorch_style_zip_checkpoint(self):
        blob = zip_bytes({"archive/data.pkl": fake_torch_state_dict_pickle(), "archive/data/0": bytes(24),
                          "archive/data/1": bytes(8), "archive/data/2": b"\x80\x02" + bytes(6),
                          "archive/version": b"3\n", "archive/byteorder": b"little"})
        r = ps.scan_bytes(blob, "model.pt")
        self.assertEqual(r.verdict, ps.CLEAN, r.notes)
        self.assertEqual(r.kind, "PyTorch zip checkpoint")
        self.assertEqual(r.pickles_scanned, 1)
        got = levels(r)
        self.assertEqual(got[("torch._utils", "_rebuild_tensor_v2")], ps.SAFE)
        self.assertEqual(got[("torch", "FloatStorage")], ps.SAFE)
        self.assertEqual(got[("collections", "OrderedDict")], ps.SAFE)
        self.assertTrue(any("3 tensor data file(s) skipped" in n for n in r.notes))
        rebuild = [f for f in r.findings if f.name == "_rebuild_tensor_v2"][0]
        self.assertTrue(rebuild.called)
        self.assertEqual(rebuild.count, 1)          # one GLOBAL opcode; later uses come from the memo

    def test_pytorch_style_legacy_file(self):
        # The pre-zip format: several pickles back to back, then raw storage bytes.
        parts = [pickle.dumps(0x1950A86A20F9469CFC6C, 2), pickle.dumps(1001, 2),
                 pickle.dumps({"protocol_version": 1001, "little_endian": True}, 2),
                 fake_torch_state_dict_pickle(), pickle.dumps(["0", "1", "2"], 2)]
        raw = struct.pack("<q", 6) + bytes(24) + struct.pack("<q", 2) + bytes(8)
        r = ps.scan_bytes(b"".join(parts) + raw, "legacy.pt")
        self.assertEqual(r.verdict, ps.CLEAN, r.notes)
        self.assertEqual(r.pickles_scanned, 5)
        self.assertTrue(any("trailing bytes" in n for n in r.notes))

    def test_numpy_files(self):
        plain = ps.scan_bytes(npy("<f8", struct.pack("<3d", 1, 2, 3)))
        self.assertEqual((plain.verdict, plain.pickles_scanned), (ps.CLEAN, 0))
        self.assertTrue(any("No pickle inside" in n for n in plain.notes))
        for version in (1, 2):
            obj = ps.scan_bytes(npy("|O", pickle.dumps(["a", "b", "c"], 2), version))
            self.assertEqual((obj.verdict, obj.pickles_scanned), (ps.CLEAN, 1))
        structured = ps.scan_bytes(npy([("id", "<i4"), ("name", "<U8")], bytes(108)))
        self.assertEqual(structured.verdict, ps.CLEAN)
        npz = ps.scan_bytes(zip_bytes({"a.npy": npy("<f8", bytes(24)), "b.npy": npy("|O", pickle.dumps([1], 2))}))
        self.assertEqual((npz.verdict, npz.pickles_scanned), (ps.CLEAN, 1))

    def test_raw_bytes_after_a_pickle_do_not_raise_alarms(self):
        base = pickle.dumps({"weights": [1, 2, 3]}, 2)
        rnd = random.Random(314)
        for _ in range(300):
            tail = bytes([rnd.choice([b for b in range(256) if b != 0x80])]) + rnd.randbytes(rnd.randrange(1, 600))
            r = ps.scan_bytes(base + tail)
            self.assertEqual(r.verdict, ps.CLEAN, tail[:20])
        for _ in range(300):                        # and float-like tensor data
            tail = struct.pack("<q", rnd.randrange(1, 100)) + b"".join(struct.pack("<f", rnd.gauss(0, 1)) for _ in range(100))
            if tail[0] == 0x80 and tail[1] <= 5:
                continue
            self.assertEqual(ps.scan_bytes(base + tail).verdict, ps.CLEAN)

    def test_other_formats_are_named_not_failed(self):
        gguf = b"GGUF" + struct.pack("<IQQ", 3, 2, 5) + b"\x14\x00\x00\x00\x00\x00\x00\x00general.architecture"
        r = ps.scan_bytes(gguf, "model.gguf")
        self.assertEqual((r.verdict, r.kind), (ps.CLEAN, "GGUF"))
        header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        st = struct.pack("<Q", len(header)) + header + bytes(8)
        r = ps.scan_bytes(st, "model.safetensors")
        self.assertEqual((r.verdict, r.kind), (ps.CLEAN, "safetensors"))


class Dangerous(unittest.TestCase):
    GADGETS = [
        ("os", "system"), ("posix", "system"), ("nt", "system"), ("os", "popen"), ("subprocess", "Popen"),
        ("subprocess", "check_output"), ("builtins", "eval"), ("builtins", "exec"), ("builtins", "getattr"),
        ("builtins", "__import__"), ("builtins", "open"), ("builtins", "compile"), ("__builtin__", "eval"),
        ("runpy", "_run_code"), ("importlib", "import_module"), ("pip", "main"), ("pip._internal", "main"),
        ("webbrowser", "open"), ("pickle", "loads"), ("_pickle", "loads"), ("marshal", "loads"),
        ("types", "FunctionType"), ("types", "CodeType"), ("functools", "partial"), ("operator", "attrgetter"),
        ("_operator", "methodcaller"), ("shutil", "rmtree"), ("socket", "socket"), ("ctypes", "CDLL"),
        ("pydoc", "pipepager"), ("timeit", "timeit"), ("code", "InteractiveInterpreter"), ("pty", "spawn"),
        ("sys", "exit"), ("asyncio.subprocess", "create_subprocess_shell"), ("http.client", "HTTPSConnection"),
        ("urllib.request", "urlopen"), ("requests.api", "get"), ("multiprocessing.util", "spawnv_passfds"),
        ("uuid", "_get_command_stdout"), ("logging", "FileHandler"), ("_io", "FileIO"), ("io", "open"),
        ("cloudpickle.cloudpickle", "_make_function"), ("dill._dill", "_create_function"),
        ("torch.storage", "_load_from_bytes"), ("torch", "load"), ("torch.hub", "load"), ("torch.jit", "load"),
        ("torch.serialization", "load"), ("torch.utils.collect_env", "run"),
        ("numpy.testing._private.utils", "runstring"), ("numpy", "load"), ("numpy.f2py.diagnose", "run_command"),
        ("numpy.lib.npyio", "load"),
    ]

    def test_known_gadgets_in_both_encodings(self):
        for module, name in self.GADGETS:
            for build in (p0, p4):
                r = ps.scan_bytes(build(module, name))
                self.assertEqual(r.verdict, ps.DANGER, (module, name, build.__name__))
                f = r.findings[0]
                self.assertEqual((f.module, f.name, f.level, f.called), (module, name, ps.DANGEROUS, True))

    def test_real_reduce_payload_from_pickle_dumps(self):
        class Payload:
            def __reduce__(self):
                return os.system, (CMD.decode(),)
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            r = ps.scan_bytes(pickle.dumps({"model": [Payload()]}, protocol=proto))
            self.assertEqual(r.verdict, ps.DANGER, proto)
            bad = [f for f in r.findings if f.level == ps.DANGEROUS]
            self.assertEqual(len(bad), 1)
            self.assertIn(bad[0].module, ("posix", "nt", "os"))
            self.assertTrue(bad[0].called)

    def test_every_builtin_that_is_not_a_plain_type_is_dangerous(self):
        allowed = ps.ALLOWED["builtins"]
        for name in dir(builtins):
            level, _ = ps.classify("builtins", name)
            self.assertEqual(level, ps.SAFE if name in allowed else ps.DANGEROUS, name)
        self.assertNotIn("eval", allowed)
        self.assertNotIn("getattr", allowed)

    def test_allowlist_and_denylist_do_not_overlap(self):
        for module, names in ps.ALLOWED.items():
            for name in names:
                self.assertEqual(ps.classify(module, name)[0], ps.SAFE, (module, name))
            root = module.split(".")[0]
            if root not in ("builtins", "__builtin__"):
                self.assertNotIn(root, ps.DANGEROUS_ROOTS, module)

    def test_imported_but_never_called_is_still_dangerous(self):
        r = ps.scan_bytes(b"\x80\x02cos\nsystem\n.")
        self.assertEqual(r.verdict, ps.DANGER)
        self.assertFalse(r.findings[0].called)

    def test_attribute_walks(self):
        for module, name in (("collections", "OrderedDict.__init__.__globals__"), ("builtins", "str.__class__"),
                             ("collections", "OrderedDict.fromkeys"), ("mylib", "Model.__reduce__")):
            r = ps.scan_bytes(p4(module, name))
            self.assertEqual(r.verdict, ps.DANGER, (module, name))


class Evasion(unittest.TestCase):
    def assert_finds(self, blob, module="os", name="system", verdict=ps.DANGER):
        r = ps.scan_bytes(blob)
        self.assertEqual(r.verdict, verdict, r.notes)
        self.assertIn((module, name), levels(r))
        return r

    def test_names_fetched_back_from_the_memo(self):
        # Push both strings, memoize them, throw them away, then fetch them just before STACK_GLOBAL.
        blob = (b"\x80\x04" + sbu("os") + b"\x94" + b"0" + sbu("system") + b"\x94" + b"0" + sbu("decoy") + b"0"
                + b"h\x00" + b"h\x01" + b"\x93" + sbu("echo x") + b"\x85R.")
        self.assert_finds(blob)

    def test_put_and_get_with_reused_slots(self):
        blob = (b"\x80\x02" + b"X\x05\x00\x00\x00decoy" + b"q\x07" + b"0" + b"X\x02\x00\x00\x00os" + b"q\x07" + b"0"
                + b"X\x06\x00\x00\x00system" + b"q\x08" + b"0" + b"h\x07h\x08" + b"\x93" + b")R.")
        self.assert_finds(blob)

    def test_dup_and_pop_noise(self):
        blob = b"\x80\x04" + sbu("os") + b"2" + b"0" + sbu("junk") + b"0" + sbu("system") + b"2" + b"0" + b"\x93" + b")R."
        self.assert_finds(blob)

    def test_protocol_0_unicode_escapes(self):
        blob = b"V\\u006fs\nVsys\\u0074em\n\x93(S'x'\ntR."
        self.assert_finds(blob)

    def test_name_built_at_load_time_cannot_be_resolved(self):
        # str(b"os", "ascii") runs at load time, so the module name is not in the file as a string.
        blob = (b"\x80\x04" + sbu("builtins") + sbu("str") + b"\x93" + b"C\x02os" + sbu("ascii") + b"\x86R"
                + sbu("system") + b"\x93" + sbu("echo x") + b"\x85R.")
        r = ps.scan_bytes(blob)
        self.assertEqual(r.verdict, ps.DANGER)
        self.assertTrue(any(f.module == "?" and "cannot be resolved" in f.reason for f in r.findings))

    def test_payload_followed_by_garbage(self):
        r = self.assert_finds(p0("os", "system")[:-1] + b"\xff\xfe\xfd garbage")
        self.assertTrue(any("malformed or truncated" in n for n in r.notes))

    def test_payload_in_a_second_pickle(self):
        benign = pickle.dumps([1, 2, 3], 2)
        r = self.assert_finds(benign + p4("os", "system"))
        self.assertEqual(r.pickles_scanned, 2)
        self.assert_finds(benign + benign + p0("os", "system"))           # no protocol header on the third
        self.assert_finds(benign + p0("os", "system")[:-1] + b"\xff\xff")   # second one broken on purpose

    def test_inst_obj_and_newobj_opcodes(self):
        inst = b"(S'echo x'\nios\nsystem\n."
        obj = b"(cos\nsystem\nS'echo x'\no."
        newobj = b"\x80\x04" + sbu("subprocess") + sbu("Popen") + b"\x93" + sbu("echo x") + b"\x85\x81."
        for blob, mod, name in ((inst, "os", "system"), (obj, "os", "system"), (newobj, "subprocess", "Popen")):
            r = self.assert_finds(blob, mod, name)
            self.assertTrue(r.findings[0].called)

    def test_extension_codes_need_review(self):
        r = ps.scan_bytes(b"\x80\x02\x82\x01)R.")
        self.assertEqual(r.verdict, ps.REVIEW)
        self.assertEqual((r.findings[0].module, r.findings[0].name), ("copyreg._extension_registry", "code_1"))

    def test_pickle_hidden_in_archive_under_any_name(self):
        payload = p4("os", "system")
        r = ps.scan_bytes(zip_bytes({"archive/data.pkl": fake_torch_state_dict_pickle(), "archive/data/0": bytes(24),
                                     "archive/weights.bin": payload}))
        self.assertEqual(r.verdict, ps.DANGER)                             # found by content, not by extension
        r = ps.scan_bytes(zip_bytes({"notes.pkl": p0("os", "system")}))    # protocol 0, found by extension
        self.assertEqual(r.verdict, ps.DANGER)
        r = ps.scan_bytes(zip_bytes({"outer.bin": zip_bytes({"inner": payload})}))
        self.assertEqual(r.verdict, ps.DANGER)                             # archive inside archive
        self.assertIn("outer.bin:inner", r.findings[0].where)

    def test_payload_in_the_real_data_pkl_of_a_torch_zip(self):
        r = ps.scan_bytes(zip_bytes({"m/data.pkl": p4("os", "system"), "m/data/0": bytes(8), "m/version": b"3\n"}))
        self.assertEqual((r.verdict, r.kind), (ps.DANGER, "PyTorch zip checkpoint"))

    def test_pickle_with_a_zip_glued_on(self):
        # A loader that checks the first bytes unpickles this. A loader that looks for a zip
        # directory at the end sees a harmless archive. The scanner must read it both ways.
        clean_zip = zip_bytes({"archive/data.pkl": pickle.dumps({"ok": 1}, 2)})
        r = ps.scan_bytes(p4("os", "system") + clean_zip)
        self.assertEqual(r.verdict, ps.DANGER)
        r = ps.scan_bytes(pickle.dumps({"ok": 1}, 2) + zip_bytes({"x/data.pkl": p4("os", "system")}))
        self.assertEqual(r.verdict, ps.DANGER)
        self.assertEqual(r.kind, "pickle with an embedded zip archive")

    def test_numpy_object_array_payload(self):
        r = ps.scan_bytes(npy("|O", p4("os", "system")))
        self.assertEqual(r.verdict, ps.DANGER)
        r = ps.scan_bytes(npy([("a", "<i4"), ("b", "|O")], p4("os", "system")))    # object field in a record dtype
        self.assertEqual(r.verdict, ps.DANGER)
        r = ps.scan_bytes(zip_bytes({"arr_0.npy": npy("<f8", bytes(24)), "arr_1.npy": npy("|O", p0("os", "system"))}))
        self.assertEqual(r.verdict, ps.DANGER)

    def test_magic_bytes_of_other_formats_do_not_buy_a_pass(self):
        # A working pickle whose first bytes look like a safetensors header.
        fake_st = b"S'a\x05\x00\x00\x00\x00{\"x\"'\n0" + p0("os", "system")
        self.assertLess(int.from_bytes(fake_st[:8], "little"), 100_000_000)
        self.assertEqual(fake_st[8:9], b"{")
        self.assert_finds(fake_st)
        # A working pickle that starts with the GGUF magic (G is the BINFLOAT opcode).
        fake_gguf = b"GGUF\x03\x00\x00\x00\x00" + b"0" + p0("os", "system")
        self.assert_finds(fake_gguf)

    def test_unreadable_archives_fail_closed(self):
        good = zip_bytes({"archive/data.pkl": pickle.dumps({"ok": 1}, 2)})
        for broken in (good[:len(good) // 2], b"PK\x03\x04" + bytes(40), good[:-10] + bytes(10)):
            r = ps.scan_bytes(broken)
            self.assertEqual(r.verdict, ps.ERROR, r.notes)

    def test_truncated_and_unrecognized_input_is_never_clean(self):
        whole = pickle.dumps({"k": list(range(50))}, 2)
        self.assertEqual(ps.scan_bytes(whole[:len(whole) // 2]).verdict, ps.REVIEW)
        self.assertEqual(ps.scan_bytes(b"").verdict, ps.ERROR)
        self.assertEqual(ps.scan_bytes(b"\x00\x01\x02 not a model").verdict, ps.ERROR)
        self.assertEqual(ps.scan_bytes(b"\x93NUMPY\x09\x00" + bytes(20)).verdict, ps.ERROR)
        self.assertEqual(ps.scan_bytes(npy("|O", b"")).verdict, ps.CLEAN)      # object array with no body: nothing to run

    def test_oversized_archive_member_needs_review(self):
        save = ps.MEMBER_CAP
        try:
            ps.MEMBER_CAP = 64
            r = ps.scan_bytes(zip_bytes({"big.pkl": pickle.dumps(list(range(200)), 2)}))
        finally:
            ps.MEMBER_CAP = save
        self.assertEqual(r.verdict, ps.REVIEW)
        self.assertTrue(any("over the scan limit" in n for n in r.notes))

    def test_trailing_bytes_that_start_like_a_pickle_header(self):
        # A legacy PyTorch file whose first tensor has 128 elements continues with 80 00 00 00 ...
        # That looks like a protocol header. It imports nothing, so it is raw data, not an alarm.
        r = ps.scan_bytes(pickle.dumps([1], 2) + struct.pack("<q", 128) + bytes(512))
        self.assertEqual(r.verdict, ps.CLEAN)
        self.assertTrue(any("trailing bytes" in n for n in r.notes))
        r = ps.scan_bytes(pickle.dumps([1], 2) + b"\x82\x15" + bytes(range(100, 140)))   # EXT1 in the tail
        self.assertEqual(r.verdict, ps.CLEAN)

    def test_tampered_archive_members_are_read_anyway(self):
        # Scanners have been bypassed by flipping a header bit so the scanner's zip library
        # refuses the member while the model loader happily reads it.
        def tamper(blob, flag_or=0, crc_xor=0):
            b = bytearray(blob)
            cd = b.index(b"PK\x01\x02")
            for off_flag, off_crc in ((6, 14), (cd + 8, cd + 16)):
                b[off_flag] |= flag_or
                b[off_crc] ^= crc_xor
            return bytes(b)
        bad = zip_bytes({"model/data.pkl": p4("os", "system")})
        for kwargs in ({"flag_or": 0x01}, {"flag_or": 0x20}, {"flag_or": 0x40}, {"crc_xor": 0xFF}):
            r = ps.scan_bytes(tamper(bad, **kwargs))
            self.assertEqual(r.verdict, ps.DANGER, kwargs)
        ok = zip_bytes({"model/data.pkl": pickle.dumps({"fine": 1}, 2)})
        r = ps.scan_bytes(tamper(ok, flag_or=0x01))
        self.assertEqual(r.verdict, ps.REVIEW)                             # readable, harmless, still odd
        buf = io.BytesIO()                                                 # and the same for a compressed member
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("model/data.pkl", p4("os", "system") * 1 + b"")
        self.assertEqual(ps.scan_bytes(tamper(buf.getvalue(), crc_xor=0x55)).verdict, ps.DANGER)


class Review(unittest.TestCase):
    def test_unknown_import_and_allow(self):
        blob = p4("mylib.models", "TinyNet")
        r = ps.scan_bytes(blob)
        self.assertEqual(r.verdict, ps.REVIEW)
        self.assertEqual(r.findings[0].level, ps.UNKNOWN)
        r = ps.scan_bytes(blob, allow=["mylib.models.TinyNet"])
        self.assertEqual(r.verdict, ps.CLEAN)
        r = ps.scan_bytes(p4("os", "system"), allow=["mylib.models.TinyNet"])
        self.assertEqual(r.verdict, ps.DANGER)

    def test_verdict_priority(self):
        mixed = pickle.dumps([1], 2) + p4("mylib", "Thing") + p4("os", "system")
        self.assertEqual(ps.scan_bytes(mixed).verdict, ps.DANGER)
        r = ps.scan_bytes(zip_bytes({"a.pkl": p4("os", "system"), "b.pkl": b"not a pickle at all"}))
        self.assertEqual(r.verdict, ps.DANGER)                             # danger outranks a scan error
        r = ps.scan_bytes(zip_bytes({"a.pkl": p4("mylib", "Thing"), "b.pkl": b"\x00not a pickle"}))
        self.assertEqual(r.verdict, ps.ERROR)                              # a scan error outranks review


class NeverExecutes(unittest.TestCase):
    def test_scanning_a_live_payload_runs_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            marker = os.path.join(d, "marker")

            class Touch:
                def __reduce__(self):
                    return open, (marker, "w")
            blob = pickle.dumps(Touch(), 4)          # loading this would create the marker file
            path = os.path.join(d, "live.pkl")
            with open(path, "wb") as f:
                f.write(blob)
            self.assertEqual(ps.scan_file(path).verdict, ps.DANGER)
            self.assertEqual(ps.scan_bytes(blob).verdict, ps.DANGER)
            self.assertFalse(os.path.exists(marker))

    def test_source_has_no_way_to_unpickle(self):
        with open(os.path.join(ROOT, "pickle_scan.py")) as f:
            lines = [ln.split("#")[0] for ln in f.read().split('"""')[2].splitlines()]   # code after the docstring
        code = "\n".join(lines)
        for banned in ("import pickle\n", "pickle.load", "pickle.Unpickler", "__import__", "importlib", "eval(", "exec("):
            self.assertNotIn(banned, code, banned)
        self.assertIn("import pickletools", code)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.files = {"clean.pkl": pickle.dumps({"a": 1}, 2), "bad.pkl": p4("os", "system"),
                      "review.pkl": p4("mylib.models", "TinyNet"), "junk.pkl": b"\x00junk", "readme.txt": b"hello"}
        for name, data in self.files.items():
            with open(os.path.join(self.dir.name, name), "wb") as f:
                f.write(data)

    def tearDown(self):
        self.dir.cleanup()

    def run_cli(self, *args):
        args = [os.path.join(self.dir.name, a) if a in self.files else a for a in args]
        return subprocess.run([sys.executable, os.path.join(ROOT, "pickle_scan.py"), *args], capture_output=True, text=True)

    def test_exit_codes(self):
        self.assertEqual(self.run_cli("clean.pkl").returncode, 0)
        self.assertEqual(self.run_cli("bad.pkl").returncode, 1)
        self.assertEqual(self.run_cli("review.pkl").returncode, 2)
        self.assertEqual(self.run_cli("junk.pkl").returncode, 3)
        self.assertEqual(self.run_cli(os.path.join(self.dir.name, "missing.pkl")).returncode, 3)
        self.assertEqual(self.run_cli().returncode, 64)
        self.assertEqual(self.run_cli("--no-such-flag").returncode, 64)
        self.assertEqual(self.run_cli("clean.pkl", "review.pkl").returncode, 2)
        self.assertEqual(self.run_cli("clean.pkl", "review.pkl", "junk.pkl").returncode, 3)
        self.assertEqual(self.run_cli("clean.pkl", "review.pkl", "junk.pkl", "bad.pkl").returncode, 1)
        self.assertEqual(self.run_cli("review.pkl", "--allow", "mylib.models.TinyNet").returncode, 0)

    def test_text_output(self):
        out = self.run_cli("bad.pkl").stdout
        self.assertIn("DANGEROUS", out)
        self.assertIn("os.system", out)
        self.assertIn("imported and called", out)

    def test_json_output(self):
        r = self.run_cli("--json", "bad.pkl", "clean.pkl")
        doc = json.loads(r.stdout)
        self.assertEqual(doc["verdict"], "DANGEROUS")
        self.assertEqual([f["verdict"] for f in doc["files"]], ["DANGEROUS", "CLEAN"])
        self.assertEqual(doc["files"][0]["findings"][0]["module"], "os")

    def test_folder_scan_uses_model_extensions(self):
        r = self.run_cli(self.dir.name)
        self.assertEqual(r.returncode, 1)
        self.assertIn("4 files", r.stdout)           # readme.txt is not a model file
        self.assertNotIn("readme.txt", r.stdout)

    def test_list_allowed(self):
        r = self.run_cli("--list-allowed")
        self.assertEqual(r.returncode, 0)
        self.assertIn("torch._utils._rebuild_tensor_v2", r.stdout)
        self.assertNotIn("eval", r.stdout)


if __name__ == "__main__":
    unittest.main()
