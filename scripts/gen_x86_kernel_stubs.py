#!/usr/bin/env python3
"""Generate Intrinsics/Compat/X86KernelStubs.cpp.

Off x86 (Apple Silicon, ARM64 Linux) the AVX2/AVX-512 kernel TUs are not
built, but the scalar dispatchers and the tests still name their entry points.
This script finds every function an AVX TU defines that a repo header declares,
and emits one stub per declaration:

  * bool *_available() / *_supported() probes return false, so the
    dispatchers always take their scalar kernel;
  * every kernel throws ErrorHandling::CPUIllegalInstruction, the same
    refusal an AVX kernel raises on an x86 CPU that lacks the feature (the
    tests' direct-kernel probes treat it as "skip"). A noexcept kernel, which
    could not throw, aborts instead.

The stubs are written against the headers' own declarations, so a signature
that drifts from its header fails to link instead of silently overloading.

Usage:
  scripts/gen_x86_kernel_stubs.py           rewrite the stub file
  scripts/gen_x86_kernel_stubs.py --check   exit 1 if the stub file is stale
"""
import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "Intrinsics" / "Compat" / "X86KernelStubs.cpp"
AVX_TU = re.compile(r"AVX(2|512)")
PROBE = re.compile(r"(available|supported)$")
ISA = re.compile(r"avx(2|512[a-z0-9]*)")


def isa_label(name: str) -> str:
    m = ISA.search(name)
    return ("AVX" + m.group(1)).upper() if m else "x86 SIMD"


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def avx_sources() -> list[pathlib.Path]:
    out = []
    for path in sorted(ROOT.rglob("*.cpp")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {"build", ".git"} or rel.parts[0].startswith("cmake-build"):
            continue
        if AVX_TU.search(rel.as_posix()):
            out.append(path)
    return out


def defined_names(source: str) -> set[str]:
    # A definition: name(params) [noexcept] {  — params contain no ';' or '{'.
    return set(re.findall(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{", source))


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


DECL = re.compile(r"^(?P<ret>.+?)\b(?P<name>[A-Za-z_]\w*)\s*\((?P<params>.*)\)\s*(?P<noexcept>noexcept)?\s*$", re.S)


def header_decls(header: str):
    """Yield (namespace, ret, name, params, noexcept) for namespace-scope function declarations."""
    text = strip_comments(header)
    text = re.sub(r"^\s*#[^\n]*", " ", text, flags=re.M)
    ns_stack: list[str | None] = []  # None = a non-namespace brace (function body, struct, ...)
    stmt = ""
    i = 0
    while i < len(text):
        ch = text[i]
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
                decl = re.sub(r"\[\[[^\]]*\]\]", " ", stmt)
                decl = " ".join(decl.split())
                m = DECL.match(decl)
                if m and "template" not in m.group("ret") and "=" not in m.group("ret"):
                    ns = "::".join(n for n in ns_stack if n)
                    yield ns, m.group("ret").strip(), m.group("name"), m.group("params"), bool(m.group("noexcept"))
            stmt = ""
        else:
            stmt += ch
        i += 1


def generate() -> str:
    sources = avx_sources()
    wanted: set[str] = set()
    headers: list[pathlib.Path] = []
    for src in sources:
        text = src.read_text()
        wanted |= defined_names(strip_comments(text))
        for inc in re.findall(r'#include\s+"([^"]+)"', text):
            # Quoted includes resolve against the includer's directory first.
            for path in (src.parent / inc, ROOT / inc):
                if path.is_file():
                    path = path.resolve()
                    if path not in headers:
                        headers.append(path)
                    break

    by_header: list[tuple[pathlib.Path, dict[str, list[str]]]] = []
    seen: set[tuple[str, str]] = set()
    for header in sorted(headers, key=lambda p: p.relative_to(ROOT).as_posix()):
        blocks: dict[str, list[str]] = {}
        for ns, ret, name, params, noexcept in header_decls(header.read_text()):
            if name not in wanted or (ns, name) in seen:
                continue
            seen.add((ns, name))
            plist = ", ".join(strip_default(p) for p in split_params(params))
            sig = f"{ret} {name}({plist}){' noexcept' if noexcept else ''}"
            if ret == "bool" and PROBE.search(name):
                body = "return false;"
            elif noexcept:
                body = f'bt_x86_kernel_unreachable("{ns}::{name}");'
            else:
                body = f'throw BeanTensor::ErrorHandling::CPUIllegalInstruction("{isa_label(name)} (not built for this non-x86 target)");'
            blocks.setdefault(ns, []).append(f"    {sig} {{ {body} }}")
        if blocks:
            by_header.append((header, blocks))

    lines = [
        "// GENERATED by scripts/gen_x86_kernel_stubs.py — do not edit by hand.",
        "/**",
        " * @file X86KernelStubs.cpp",
        " * @brief Non-x86 stand-ins for every AVX2/AVX-512 kernel entry point.",
        " * @internal",
        " * Built only when the target is not x86-64 (CMake BT_ARCH_X86=OFF), in place",
        " * of the AVX TUs. Probes return false so every dispatcher takes its scalar",
        " * kernel; called directly, a kernel throws CPUIllegalInstruction exactly as",
        " * an AVX kernel does on an x86 CPU that lacks its feature.",
        " * @endinternal",
        " */",
    ]
    needs_trap = any("bt_x86_kernel_unreachable" in d for _, b in by_header for defs in b.values() for d in defs)
    if needs_trap:
        lines += ["#include <cstdio>", "#include <cstdlib>", ""]
    lines += [
        '#include "Helpers/Errors.h"',
    ]
    lines += [f'#include "{h.relative_to(ROOT).as_posix()}"' for h, _ in by_header]
    lines += [
        "",
        "// Declarations name their parameters; the stubs never read them.",
        "#if defined(__GNUC__)",
        '#pragma GCC diagnostic ignored "-Wunused-parameter"',
        "#endif",
    ]
    if needs_trap:
        lines += [
            "",
            "namespace {",
            "    [[noreturn]] void bt_x86_kernel_unreachable(const char* const kernel) {",
            '        std::fprintf(stderr, "BeanTensor: x86 SIMD kernel %s reached on a non-x86 build\\n", kernel);',
            "        std::abort();",
            "    }",
            "}",
        ]
    for header, blocks in by_header:
        for ns, defs in blocks.items():
            lines += ["", f"// {header.relative_to(ROOT).as_posix()}", f"namespace {ns} {{"] + defs + ["}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the stub file is out of date")
    args = parser.parse_args()
    content = generate()
    if args.check:
        if not OUT.is_file() or OUT.read_text() != content:
            print(f"{OUT.relative_to(ROOT)} is stale: run scripts/gen_x86_kernel_stubs.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
