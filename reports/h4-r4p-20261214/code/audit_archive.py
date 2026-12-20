"""Compare the authorized original archive to an unpinned R4p checkout."""

import ast
import base64
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import marshal
import sys
import tarfile
import zipfile
from pathlib import Path

ARCHIVE = "077dd9b4bd9874c1edb3b2a79f50db9ee624b500b87ecde51a42a6d6ab7a4ce6"  # pragma: allowlist secret  (public artifact or Git digest)
BASE = "8cf18bfddf40de4c92a79a88654c558fdba4987a"  # pragma: allowlist secret  (public artifact or Git digest)
COMMIT = "f85c9d2384cb02ae8cd5609b2d839e1e42a34a29"  # pragma: allowlist secret  (public artifact or Git digest)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(kind, data):
    return hashlib.sha1(kind + b" " + str(len(data)).encode() + b"\0" + data).digest()


def tree(items):
    bydir = {}
    entries = {}
    for path, (mode, raw) in items.items():
        name, sep, rest = path.partition("/")
        if sep:
            bydir.setdefault(name, {})[rest] = (mode, raw)
        else:
            entries[name] = mode + b" " + name.encode() + b"\0" + git(b"blob", raw)
    for name, subtree in bydir.items():
        entries[name + "/"] = b"40000 " + name.encode() + b"\0" + tree(subtree)
    return git(b"tree", b"".join(entries[k] for k in sorted(entries)))


def audit(archive, root):
    assert sha(archive.read_bytes()) == ARCHIVE
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive.read_bytes()))) as z:
        names = z.getnames()
        assert len(set(names)) == len(names)

        def read(k):
            item = z.getmember("ab274/" + k)
            assert item.isfile()
            return z.extractfile(item).read()

        assert sha(read("candidate4.json")) == read("r4inputs").decode().split()[0]
        closure = read("r4closure")
        assert sha(closure).encode() in read("candidate4.json")
        refs = {}
        for line in closure.decode().splitlines():
            value, key = line.split("  ", 1)
            assert key not in refs
            refs[key] = value
            if not key.startswith("/"):
                assert sha(read(key)) == value
        commit = read("r4commit")
        assert git(b"commit", commit).hex() == COMMIT
        assert commit.splitlines()[1] == b"parent " + BASE.encode()
        items = {
            k.removeprefix("ab274/R4/"): (
                b"100755" if z.getmember(k).mode & 0o100 else b"100644",
                read(k[6:]),
            )
            for k in names
            if k.startswith("ab274/R4/") and z.getmember(k).isfile()
        }
        tree_id = tree(items).hex()
        assert commit.splitlines()[0] == b"tree " + tree_id.encode()
        assert read("native/scan.c") == items["tools/h4_native_scan/scan.c"][1]
        for name in ("scan.c", "pin.py"):
            key = "tools/h4_native_scan/" + name
            assert (root / key).read_bytes() == items[key][1]
        module = "src/vllm_hust_ext/capability_declaration.py"
        original = (root / module).read_bytes()
        source = items[module][1]
        marker = b"_NATIVE_SCAN: tuple[str, str] | None = "
        (line,) = [s for s in source.splitlines() if s.startswith(marker)]
        path, digest = ast.literal_eval(line[len(marker) :].decode())
        assert digest == sha(read("native/scan.so")) and path.endswith(
            "/native/scan.so"
        )
        assert (
            original.replace(marker + b"None", marker + ascii((path, digest)).encode())
            == source
        )
        sources = {
            str(p.relative_to(root).as_posix()): p.read_bytes()
            for p in (root / "src/vllm_hust_ext").rglob("*.py")
        }
        assert set(sources) == {
            k for k in items if k.startswith("src/vllm_hust_ext/") and k.endswith(".py")
        }
        assert [k for k, v in sources.items() if v != items[k][1]] == [module]
        site = {
            k.removeprefix("R4p/site/"): read(k)
            for k in refs
            if k.startswith("R4p/site/")
        }
        assert set(site) == {
            k.removeprefix("ab274/R4p/site/")
            for k in names
            if k.startswith("ab274/R4p/site/") and z.getmember(k).isfile()
        }
        (wheel,) = [k for k in refs if k.startswith("R4wheels/")]
        with zipfile.ZipFile(io.BytesIO(read(wheel))) as wh:
            (record,) = [k for k in wh.namelist() if k.endswith(".dist-info/RECORD")]
            entries = list(csv.reader(io.StringIO(wh.read(record).decode())))
            assert len(entries) == len(wh.namelist()) == len({r[0] for r in entries})
            assert set(wh.namelist()) == {r[0] for r in entries}
            for key, h, n in entries:
                if key == record:
                    assert not h and not n
                    continue
                raw = wh.read(key)
                assert site[key] == raw and len(raw) == int(n)
                assert (
                    h
                    == "sha256="
                    + base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
                    .rstrip(b"=")
                    .decode()
                )
                if key.endswith(".py"):
                    assert raw == items["src/" + key][1]
        sources_site = {k: v for k, v in site.items() if k.endswith(".py")}
        verified = 0
        for key, data in sources_site.items():
            origin = path.removesuffix("native/scan.so") + "R4p/site/" + key
            cache = importlib.util.cache_from_source(key).replace("\\", "/")
            raw = site[cache]
            assert (
                raw[:16]
                == importlib.util.MAGIC_NUMBER
                + b"\x03\0\0\0"
                + importlib.util.source_hash(data)
            )
            code = compile(data, origin, "exec", dont_inherit=True, optimize=0)
            if raw[16:] == marshal.dumps(code):
                verified += 1
        assert verified == 82
        assert len(sources_site) == sum(k.endswith(".pyc") for k in site) == 82
        return dict(
            archive=ARCHIVE,
            base=BASE,
            commit=COMMIT,
            tree=tree_id,
            tracked=len(items),
            candidate=sha(read("candidate4.json")),
            patch=sha(read("r4.patch")),
            installed_diff=sha(read("r4installed.patch")),
            closure=sha(closure),
            external_hashes_only=sum(k.startswith("/") for k in refs),
            scanner_source=sha(read("native/scan.c")),
            scanner_binary=digest,
            wheel_sha256=refs[wheel],
            wheel_bytes=len(read(wheel)),
            wheel_members=len(entries),
            unbound_module=sha(original),
            bound_module=sha(source),
            site_files=len(site),
            pyc_headers=len(sources_site),
            byte_exact_recompilations=verified,
            python=sys.version.split()[0],
            manager_unbound={k: sha(v) for k, v in sorted(sources.items())},
        )


if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 12):
        sys.exit("Use unoptimized CPython 3.12")
    print(
        json.dumps(
            audit(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True
        )
    )
