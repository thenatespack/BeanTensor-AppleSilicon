#!/usr/bin/env python3
"""Generate Metal/MetalKernelStubs.cpp.

Every GPU entry point has a CPU-only-build stub, an inline function inside a
`#if !defined(USE_HIP) && !defined(USE_CUDA) && !defined(USE_METAL)` block that
throws GPUTaskOnCPUBuild. A Metal build skips those blocks, so each entry point
needs a real definition. This script emits one for every entry point that no
Metal implementation file defines yet:

- When a CPU twin exists (same name with _cpu for _gpu, same namespace and
  parameter count), the definition is a host fallback: BT_METAL_ON_HOST runs
  the CPU function over CPU aliases of the shared Metal buffers, so the op
  works (bit identical to the CPU backend) before it has a Metal kernel.
- Otherwise it throws ErrorHandling::NotImplemented naming the function.

Porting an op = define its *_gpu function(s) in a Metal implementation file
(*Metal.cpp, *.mm, or Metal/**/*.cpp) and rerun this script: the fallback drops out.
All overloads of a name are skipped together, so port overload sets as a unit.

Usage:
  scripts/gen_metal_kernel_stubs.py           rewrite the stub file
  scripts/gen_metal_kernel_stubs.py --check   exit 1 if the stub file is stale
"""
import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "Metal" / "MetalKernelStubs.cpp"
GUARD = "#if !defined(USE_HIP) && !defined(USE_CUDA) && !defined(USE_METAL)"
SKIP_DIRS = {"build", ".git", "scratch", "tests", "benchmark", "comparison", "demos", "python", "datasets"}
STUB = re.compile(
    r"inline\s+void\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<params>[^{};]*)\)\s*\{\s*"
    r"throw\s+ErrorHandling::GPUTaskOnCPUBuild\(\);\s*\}",
    re.S,
)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def repo_files(*patterns: str) -> list[pathlib.Path]:
    out = []
    for pattern in patterns:
        for path in ROOT.rglob(pattern):
            rel = path.relative_to(ROOT)
            if rel.parts[0] in SKIP_DIRS or rel.parts[0].startswith("cmake-build"):
                continue
            out.append(path)
    return sorted(set(out))


def metal_defined_names() -> set[str]:
    names: set[str] = set()
    for path in repo_files("*.cpp", "*.mm"):
        rel = path.relative_to(ROOT).as_posix()
        if path == OUT:
            continue
        if not (path.suffix == ".mm" or path.stem.endswith("Metal") or rel.startswith("Metal/")):
            continue
        text = strip_comments(path.read_text())
        names |= set(re.findall(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{", text))
    return names


def guarded_blocks(text: str):
    """Yield the text of each GUARD ... matching #endif block."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].strip() == GUARD:
            depth, body = 0, []
            i += 1
            while i < len(lines):
                s = lines[i].strip()
                if re.match(r"#\s*if", s):
                    depth += 1
                elif re.match(r"#\s*endif", s):
                    if depth == 0:
                        break
                    depth -= 1
                body.append(lines[i])
                i += 1
            yield "\n".join(body)
        i += 1


def stubs_in(block: str):
    """Yield (namespace, name, params) for each stub, tracking namespace braces."""
    text = strip_comments(block)
    ns_stack: list[str | None] = []
    pos = 0
    while pos < len(text):
        m = STUB.match(text, pos)
        if m:
            ns = "::".join(n for n in ns_stack if n)
            yield ns, m.group("name"), " ".join(m.group("params").split())
            pos = m.end()
            continue
        ch = text[pos]
        if ch == "{":
            nm = re.search(r"\bnamespace\s+([\w:]+)\s*$", text[:pos])
            ns_stack.append(nm.group(1) if nm else None)
        elif ch == "}":
            if ns_stack:
                ns_stack.pop()
        pos += 1


DECL = re.compile(r"^(?P<ret>.+?)\b(?P<name>[A-Za-z_]\w*)\s*\((?P<params>.*)\)\s*(?P<noexcept>noexcept)?\s*$", re.S)


def split_params(params: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in params:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def strip_default(param: str) -> str:
    depth = 0
    for i, ch in enumerate(param):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "=" and depth == 0:
            return param[:i].strip()
    return param.strip()


def declarations(text: str):
    """Yield (namespace, ret, name, params) for namespace-scope function declarations outside GUARD blocks."""
    kept, skipping, depth = [], False, 0
    for line in text.split("\n"):
        s = line.strip()
        if not skipping and s == GUARD:
            skipping, depth = True, 0
            continue
        if skipping:
            if re.match(r"#\s*if", s):
                depth += 1
            elif re.match(r"#\s*endif", s):
                if depth == 0:
                    skipping = False
                else:
                    depth -= 1
            continue
        kept.append(line)
    text = strip_comments("\n".join(kept))
    text = re.sub(r"^\s*#[^\n]*", " ", text, flags=re.M)
    ns_stack: list[str | None] = []
    stmt = ""
    for ch in text:
        if ch == "{":
            m = re.search(r"\bnamespace\s+([\w:]*)\s*$", stmt)
            ns_stack.append(m.group(1) if m else None)
            stmt = ""
        elif ch == "}":
            if ns_stack:
                ns_stack.pop()
            stmt = ""
        elif ch == ";":
            if all(n is not None for n in ns_stack):
                decl = " ".join(re.sub(r"\[\[[^\]]*\]\]", " ", stmt).split())
                m = DECL.match(decl)
                if m and "template" not in m.group("ret") and "=" not in m.group("ret"):
                    ns = "::".join(n for n in ns_stack if n)
                    plist = ", ".join(strip_default(x) for x in split_params(m.group("params")))
                    yield ns, m.group("ret").strip(), m.group("name"), plist
            stmt = ""
        else:
            stmt += ch


def declaring_header(path: pathlib.Path) -> pathlib.Path | None:
    """The header whose declarations the stubs implement: the sibling .h that includes this .hpp."""
    if path.suffix != ".hpp":
        return None
    for h in sorted(path.parent.glob("*.h")):
        if f'#include "{path.name}"' in h.read_text():
            return h
    return None


TENSOR_H = ROOT / "Tensor" / "Tensor.h"
TYPE_WORDS = {"const", "volatile", "unsigned", "signed", "long", "short", "int", "char"}


def param_type(param: str) -> str:
    """The parameter's type with any declared name removed."""
    tokens = param.split()
    if len(tokens) >= 2 and re.fullmatch(r"[A-Za-z_]\w*", tokens[-1]) and tokens[-1] not in TYPE_WORDS \
            and tokens[-2] not in {"const", "unsigned", "signed"}:
        return " ".join(tokens[:-1])
    return param.strip()


def definition(ns: str, name: str, params: str, decls) -> str:
    plist = [param_type(x) for x in split_params(params)] if params.strip() else []
    twin = name[:-len("_gpu")] + "_cpu" if name.endswith("_gpu") else None
    has_twin = twin is not None and any(
        d_name == twin and d_ns == ns and len(split_params(d_params)) == len(plist)
        for d_ns, _, d_name, d_params in decls
    )
    if has_twin and plist:
        named = ", ".join(f"{t} a{i}" for i, t in enumerate(plist))
        args = ", ".join(f"a{i}" for i in range(len(plist)))
        return f"    void {name}({named}) {{ BT_METAL_ON_HOST({twin}, {args}); }}"
    return f'    void {name}({", ".join(plist)}) {{ throw BeanTensor::ErrorHandling::NotImplemented("{name} on the Metal backend"); }}'


def generate() -> str:
    implemented = metal_defined_names()
    includes: list[str] = []
    blocks: list[tuple[str, str, list[str]]] = []  # (source rel path, namespace, defs)
    seen: set[tuple[str, str, str]] = set()
    for path in repo_files("*.hpp", "*.h", "*.cpp"):
        text = path.read_text()
        if GUARD not in text:
            continue
        rel = path.relative_to(ROOT).as_posix()
        header = declaring_header(path)
        wanted = {name for block in guarded_blocks(text) for _, name, _ in stubs_in(block)} - implemented
        # Signatures come from the real declarations (the declaring header, or
        # this file outside the guard): the inline stubs may differ in
        # constness and would define an overload nobody calls.
        decl_text = (header.read_text() if header is not None else "") + "\n" + text
        by_ns: dict[str, list[str]] = {}
        all_decls = list(declarations(decl_text)) + list(declarations(TENSOR_H.read_text()))
        for ns, ret, name, params in declarations(decl_text):
            if name not in wanted or (ns, name, params) in seen:
                continue
            if ret != "void":
                raise SystemExit(f"{rel}: {name} returns {ret}; only void GPU entry points are stubbed")
            seen.add((ns, name, params))
            by_ns.setdefault(ns, []).append(definition(ns, name, params, all_decls))
        missing = wanted - {n for _, _, n, _ in declarations(decl_text)}
        if missing:
            raise SystemExit(f"{rel}: no declaration found for {sorted(missing)}")
        if not by_ns:
            continue
        if header is not None:
            inc = header.relative_to(ROOT).as_posix()
            if inc not in includes:
                includes.append(inc)
        for ns, defs in by_ns.items():
            blocks.append((rel, ns, defs))

    lines = [
        "// GENERATED by scripts/gen_metal_kernel_stubs.py — do not edit by hand.",
        "/**",
        " * @file MetalKernelStubs.cpp",
        " * @brief Metal-build definitions for every GPU entry point not yet ported to Metal.",
        " * @internal",
        " * Each runs the op's CPU twin over CPU aliases of the shared Metal buffers",
        " * (BT_METAL_ON_HOST), or throws ErrorHandling::NotImplemented when there is",
        " * none. Porting an op removes its definition on the next regeneration.",
        " * @endinternal",
        " */",
        "#if defined(USE_METAL)",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        '#include "Helpers/Errors.h"',
        '#include "Metal/MetalOps.h"',
        '#include "Tensor/Tensor.h"',
    ]
    lines += [f'#include "{inc}"' for inc in sorted(includes)]
    lines += [
        "",
        "// The NotImplemented definitions never read their parameters.",
        "#if defined(__GNUC__)",
        '#pragma GCC diagnostic ignored "-Wunused-parameter"',
        "#endif",
    ]
    for rel, ns, defs in blocks:
        lines += ["", f"// {rel}", f"namespace {ns} {{"] + defs + ["}"]
    lines += ["#endif", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the stub file is out of date")
    args = parser.parse_args()
    content = generate()
    if args.check:
        if not OUT.is_file() or OUT.read_text() != content:
            print(f"{OUT.relative_to(ROOT)} is stale: run scripts/gen_metal_kernel_stubs.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
