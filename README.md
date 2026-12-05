# model-pickle-scan

Loading a `.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl` or object-dtype `.npy` file runs code that the file's author chose. This tool tells you what that code would be without loading the file.

One file of pure Python. Standard library only. Python 3.10 or newer. It never calls `pickle.load`, never imports what the file names, and never executes anything from the file.

```
$ python3 pickle_scan.py suspicious_model.pt
suspicious_model.pt: DANGEROUS  [PyTorch zip checkpoint, 1 pickle stream(s) scanned]
  DANGEROUS os.system  [imported and called, 1x, archive/data.pkl at byte 14]
            module 'os' gives code execution, process, file or network access
  note: suspicious_model.pt: 1 tensor data file(s) skipped (raw bytes, never unpickled).
$ echo $?
1
```

## Why another scanner

Most pickle scanners keep a list of bad imports and pass everything else. Each time someone finds a callable the list missed, the scanner has a bypass. The public advisory record for this class of tool is long.

This one works the other way round. **A file is CLEAN only when every import in it is on a short allowlist of constructors that build data and nothing else.** Anything not on the list is reported, and the exit code is not zero. The list of known-bad modules only decides whether the report says DANGEROUS or UNKNOWN.

## What it reads

| Format | How it is recognized | What gets scanned |
|---|---|---|
| Raw pickle, protocols 0 to 5 | by content | every pickle stream in the file, one after another |
| PyTorch zip checkpoint (`torch.save` since 1.6) | zip magic, a `data.pkl` member | every member that is a pickle by content or by name; raw tensor data is skipped |
| PyTorch legacy file | by content | all of its back-to-back pickles; trailing tensor bytes are noted and left alone |
| NumPy `.npy` | magic bytes | the pickle body, if the header declares an object dtype |
| NumPy `.npz`, any other zip | zip magic | each member as above, including archives inside archives |

The file extension is never trusted. GGUF and safetensors files are named as such, but only after they have also been read as a pickle and found to import nothing.

## Verdicts and exit codes

| Verdict | Exit | Meaning |
|---|---|---|
| CLEAN | 0 | Every import is on the allowlist, or there are none |
| DANGEROUS | 1 | A known code-execution, process, file or network primitive, an import that cannot be resolved without running the file, or an attribute walk |
| REVIEW | 2 | An import that is not on the allowlist, a damaged pickle, or an archive member that had to be read around the zip module |
| ERROR | 3 | Could not be scanned: unreadable, unrecognized, or an archive with bytes its directory does not list |

Usage errors exit 64. With several files the worst verdict wins, in the order DANGEROUS, ERROR, REVIEW, CLEAN.

Your own model classes will show up as REVIEW. Once you have looked at them, say so:

```
$ python3 pickle_scan.py full_model.pkl
full_model.pkl: REVIEW  [pickle, 1 pickle stream(s) scanned]
  UNKNOWN   mylib.models.TinyNet  [imported and called, 1x, full_model.pkl at byte 25]
            not on the allowlist
$ python3 pickle_scan.py full_model.pkl --allow mylib.models.TinyNet
full_model.pkl: CLEAN  [pickle, 1 pickle stream(s) scanned]
```

Other options: `--json` for machine-readable output, `-v` to list allowlisted imports too, `--list-allowed` to print the whole allowlist (128 entries; the PyTorch ones mirror PyTorch's own `weights_only` list). Pass a folder to scan every model file under it.

## From Python

```python
import pickle_scan

report = pickle_scan.scan_file("model.pt", allow=["mylib.models.TinyNet"])
report.verdict            # "CLEAN", "REVIEW", "DANGEROUS" or "ERROR"
for f in report.findings:
    print(f.level, f.module, f.name, f.called, f.where, f.offset)
report.notes              # plain-language remarks

pickle_scan.scan_bytes(blob)                    # same, for bytes already in memory
pickle_scan.classify("builtins", "eval")        # ('dangerous', 'builtin that is not a plain data type')
```

## The tricks it is built for

Each row is a test in `tests/test_pickle_scan.py`.

| Trick | What the scanner does |
|---|---|
| Module and function names pushed as strings, stored in the memo, popped, and fetched back later | Runs a symbolic stack and memo, so `STACK_GLOBAL` resolves to the real names |
| A name computed at load time, such as `str(b"os", "ascii")` | Reports an unresolvable import as DANGEROUS |
| Payload first, then deliberate garbage so parsers give up | Keeps everything seen before the break. A damaged file is never CLEAN |
| A harmless first pickle with the payload in a second one behind it | Scans every stream in the file |
| A pickle inside a zip under an innocent name or extension | Members are identified by their bytes |
| A zip glued onto the end of a pickle, so two loaders see two different files | Reads the file both ways |
| A header bit flipped or a checksum changed so the scanner's zip library refuses a member the model loader will still read | Reads the member's bytes directly and scans them |
| An archive whose directory lists fewer files than it holds | Compares the directory with the bytes on disk and fails closed |
| First bytes that imitate GGUF or safetensors | Magic numbers earn nothing. The file is read as a pickle first |
| `INST`, `OBJ`, `NEWOBJ` and extension-code opcodes instead of the usual `GLOBAL` and `REDUCE` | All handled |
| `collections` plus a dotted name that walks to `__globals__` | Allowlist entries are exact. Attribute walks are DANGEROUS |
| Payload in a NumPy object array, in a record dtype field, or in an `.npz` | Parses the header with `ast.literal_eval` and scans the pickle body |

## Tests

```
python3 -m unittest discover -s tests -v
```

41 tests, under 2 seconds, offline. They cover:

- **Clean files stay clean.** Plain data and standard containers at every pickle protocol, a PyTorch-style zip checkpoint, a legacy multi-pickle file, NumPy plain, object, record and `.npz` files, and about 600 clean pickles followed by random or float-like trailing bytes with zero alarms.
- **Known gadgets.** 55 import targets (process, eval, network, file, nested unpickling, PyTorch and NumPy loader gadgets), each in two encodings. Every name in `dir(builtins)` that is not a plain data type must classify as DANGEROUS.
- **Evasions.** Everything in the table above.
- **It runs nothing.** A pickle that would create a marker file if loaded is scanned twice; the marker must not exist afterward. The source is checked for any way to unpickle or import.
- **Command line.** All five exit codes, JSON output, folder scans, `--allow`.

Eight bugs were planted on purpose during development (unknown imports passing, a wrong memo slot, stopping after the first stream, loose object-dtype detection, and removing the polyglot check, the raw-member fallback, the directory check and the dunder rule). Each one turned the suite red.

### Check against a public corpus

During development the scanner was run on the test corpus of the [picklescan](https://github.com/mmaitre314/picklescan) project: 95 files, including 45 proof-of-concept pickles from published GitHub security advisories and five archives with tampered zip headers or checksums.

| Files | Result |
|---|---|
| 45 advisory samples | DANGEROUS, all 45 |
| 38 other hostile samples, including the five tampered archives | DANGEROUS, all 38 |
| 1 hostile sample packed in a 7z archive | ERROR (7z is not opened; exit 3) |
| 9 benign fixtures: two PyTorch checkpoints (zip and legacy format), six NumPy files, one plain pickle | CLEAN, all 9 |
| 2 files that are not valid pickles | REVIEW and ERROR |

No hostile file came back CLEAN. The corpus is not included here; it belongs to that project.

## Honest limits

- **CLEAN means "imports only allowlisted constructors". It does not mean the weights are good.** A model can be backdoored in its numbers. This tool does not look at them.
- **Static analysis has edges.** The scanner models the standard unpickler. A custom `Unpickler` subclass, a registered `copyreg` extension, or a loader with its own `persistent_load` can change what a pickle does.
- **Pickle only.** Keras Lambda layers, TorchScript code, ONNX custom operators and chat templates in GGUF are other ways a model file can carry behavior. None is covered.
- **Inside archives, protocol 0 and 1 pickles are found only under a pickle file extension.** They have no header to recognize. At the top level every file is tried as a pickle.
- **7z and tar are not opened.** They exit 3, which is a failure, not a pass.
- **joblib files with arrays stored inline** can read as damaged and come back REVIEW.
- **TorchScript archives** come back REVIEW because their `__torch__` classes are not on the allowlist.
- **The PyTorch tests in this repo build files to the documented layout with stand-in modules.** No PyTorch install was used. The real PyTorch-written files in the corpus above were the check on that.
- **Trailing bytes after a pickle are treated as raw data unless they import something.** That matches how loaders behave, and it means a truncated second pickle with no imports is a note, not an alarm.
- Archive members over 256 MB are not read into memory and come back REVIEW.

The better fix is to not unpickle untrusted files at all. Prefer [safetensors](https://github.com/huggingface/safetensors), and use `torch.load(..., weights_only=True)`, which became the default in PyTorch 2.6. Use this scanner for the files you cannot avoid, and in CI. For a second opinion, [picklescan](https://github.com/mmaitre314/picklescan) and [fickling](https://github.com/trailofbits/fickling) are mature tools with a different design.

## References

- Python docs, [pickle: "The pickle module is not secure"](https://docs.python.org/3/library/pickle.html)
- PyTorch, [serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.html) and the [weights_only default change](https://dev-discuss.pytorch.org/t/bc-breaking-change-torch-load-is-being-flipped-to-use-weights-only-true-by-default-in-the-nightlies-after-137602/2573)
- NumPy, [the .npy format](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)

## License

MIT. See LICENSE.

## Support

If this project saved you time, you can support its development on Ko-fi: https://ko-fi.com/shirebound
