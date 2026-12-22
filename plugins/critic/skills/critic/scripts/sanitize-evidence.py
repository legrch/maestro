#!/usr/bin/env python3
"""Sanitize complete External packets without sessions or source snapshots."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterable
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_sanitizer import SanitizedEvidence, sanitize, sanitize_stream

DEFAULT_MAX_PROMPT_BYTES = 16 * 1024 * 1024

SAFE_ENV_SUFFIXES = (".example", ".sample", ".template", ".dist")


PROTECTED_DIRS = {
    ".git",
    ".gemini",
    ".hg",
    ".svn",
    ".aws",
    ".azure",
    ".direnv",
    ".gnupg",
    ".kube",
    ".secrets",
    ".ssh",
    ".terraform",
    "secrets",
}


DEPENDENCY_DIRS = {
    ".venv",
    "node_modules",
    "vendor",
    "__pycache__",
}


SECRET_FILENAMES = {
    ".git-credentials",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials",
    "credentials.json",
    "docker-config.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "terraform.tfstate",
}


SECRET_SUFFIXES = {
    ".jks",
    ".key",
    ".keystore",
    ".kdbx",
    ".p12",
    ".pfx",
    ".pem",
    ".tfstate",
    ".tfvars",
}


PRIVATE_KEY_HEADER_RE = re.compile(
    rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
)


HIGH_CONFIDENCE_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("aws-access-key", re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("github-token", re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("gitlab-token", re.compile(rb"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("anthropic-token", re.compile(rb"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai-token", re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("google-api-key", re.compile(rb"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("slack-token", re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    (
        "bearer-token",
        re.compile(rb"(?i)\bBearer[ \t]+[A-Za-z0-9._~+/=-]{24,}\b"),
    ),
    (
        "jwt",
        re.compile(
            rb"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
    ),
    (
        "embedded-url-credentials",
        re.compile(rb"://[^/\s:@]+:[^/\s@]{8,}@"),
    ),
)


ENVIRONMENT_LOOKUP_VALUE_PATTERN = rb"""(?-i:
  (?:
    os\.(?:Getenv|LookupEnv|getenv)|
    os\.environ\.get|
    getenv|
    System\.getenv|
    Environment\.GetEnvironmentVariable|
    (?:std::)?env::var
  )
  \([ \t]*(?:"[A-Z_][A-Z0-9_]*"|'[A-Z_][A-Z0-9_]*')[ \t]*\)
)"""


CREDENTIAL_ASSIGNMENT_RE = re.compile(
    rb"""(?imx)
    (?P<prefix>
      \b
      (?P<key>
        (?:[a-z0-9]+[._-])*
        (?:
          api[_-]?key|
          access[_-]?token|
          auth[_-]?token|
          bearer[_-]?token|
          refresh[_-]?token|
          password|
          passwd|
          client[_-]?secret|
          private[_-]?key|
          secret[_-]?access[_-]?key|
          aws[_-]?secret[_-]?access[_-]?key
        )
      )
      [ \t]*(?:(?:[?!][ \t]*)?:|=)[ \t]*
    )
    (?P<value>
      """
    + ENVIRONMENT_LOOKUP_VALUE_PATTERN
    + rb"""|
      "[^"\r\n]*"|
      '[^'\r\n]*'|
      \$\{[A-Za-z_][A-Za-z0-9_]*\}|
      [^\s\#,;\"'`}\])]+
    )
    """
)


EMPTY_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    rb"(?im)^(?P<indent>[ \t]*)(?P<key>[A-Za-z0-9_.-]+)[ \t]*[:=][ \t]*(?:#[^\r\n]*)?\r?$"
)


QUOTED_NAME_RE = re.compile(
    rb"(?P<quote>[\"'])(?P<name>[A-Za-z0-9_.-]+)(?P=quote)"
)


YAML_BLOCK_SCALAR_RE = re.compile(
    rb"^[|>](?:(?:[+-][1-9]?)|(?:[1-9][+-]?))?$"
)


SENSITIVE_LINE_RE = re.compile(
    rb"""(?mx)
    ^(?P<prefix>
      [ \t]*(?:export[ \t]+)?
      [A-Za-z_][A-Za-z0-9_.-]*[ \t]*[:=][ \t]*
    )
    (?P<value>.*?)
    (?P<suffix>[ \t]*(?:\#.*)?(?:\r?\n|$))
    """
)


STATIC_PLACEHOLDER_VALUES = {
    b"changeme",
    b"dummy",
    b"example",
    b"fake",
    b"placeholder",
    b"redacted",
    b"replace",
    b"sample",
    b"test",
    b"xxxxx",
}


REDACTION_MARKER_RE = re.compile(rb"(?i)^<redacted(?::[a-z0-9_-]+)?>$")


TEMPLATE_REFERENCE_RE = re.compile(
    rb"""(?x)
    ^(?:
      \$\{[^{}\r\n]+\}|
      \{\{[^{}\r\n]+\}\}|
      \$[A-Za-z_][A-Za-z0-9_]*
    )$
    """
)


SECRET_REFERENCE_RE = re.compile(
    rb"""(?ix)
    ^(?:vault|secretref)(?:::|://|[.:/])[A-Za-z0-9_./:@${}\[\]-]+$
    """
)


DYNAMIC_VALUE_RE = re.compile(
    rb"""(?ix)
    (?:
      """
    + ENVIRONMENT_LOOKUP_VALUE_PATTERN
    + rb"""|
      [A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+
      |
      [A-Za-z_][A-Za-z0-9_.:]*\(\)
    )
    """
)


FORMAT_SPEC_SYNTAX_RE = re.compile(
    r"""(?x)
    (?:[^\r\n{}][<>=^]|[<>=^])?
    [-+ ]?
    z?
    \#?
    0?
    \d*
    [_,]?
    (?:\.\d+)?
    [bcdeEfFgGnosxX%]?
    """
)


class EvidenceError(RuntimeError):
    pass


def secret_path_reason(relative: PurePosixPath) -> str | None:
    parts = tuple(part.lower() for part in relative.parts)
    if any(part in PROTECTED_DIRS for part in parts[:-1]):
        return "protected-directory"
    if any(part in DEPENDENCY_DIRS for part in parts[:-1]):
        return "dependency-directory"
    name = parts[-1]
    if name in SECRET_FILENAMES:
        return "credential-filename"
    if name == ".env" or name.endswith(".env"):
        return "environment-file"
    if (name.startswith(".env.") or ".env." in name) and not name.endswith(
        SAFE_ENV_SUFFIXES
    ):
        return "environment-file"
    if PurePosixPath(name).suffix.lower() in SECRET_SUFFIXES:
        return "credential-extension"
    return None


def assignment_value_is_secret(raw_value: bytes) -> bool:
    value = raw_value.strip()
    quoted = (
        len(value) >= 2
        and value[:1] == value[-1:]
        and value[:1] in {b'"', b"'"}
    )
    if quoted:
        value = value[1:-1].strip()
    lowered = value.lower()
    if not value or lowered in {b"null", b"none", b"true", b"false"}:
        return False
    if lowered in STATIC_PLACEHOLDER_VALUES:
        return False
    if REDACTION_MARKER_RE.fullmatch(value):
        return False
    if TEMPLATE_REFERENCE_RE.fullmatch(value):
        return False
    if SECRET_REFERENCE_RE.fullmatch(value):
        return False
    if not quoted and DYNAMIC_VALUE_RE.fullmatch(value):
        return False
    return True


FORWARD_REF_BUILTINS = frozenset(
    {
        "Any",
        "Annotated",
        "Awaitable",
        "BinaryIO",
        "bool",
        "bytearray",
        "bytes",
        "ByteString",
        "Callable",
        "ClassVar",
        "Collection",
        "complex",
        "Concatenate",
        "Coroutine",
        "dict",
        "Final",
        "float",
        "frozenset",
        "Generator",
        "Hashable",
        "int",
        "Iterable",
        "Iterator",
        "list",
        "Literal",
        "Mapping",
        "memoryview",
        "Never",
        "NoReturn",
        "None",
        "NotRequired",
        "Optional",
        "ReadOnly",
        "Sequence",
        "Self",
        "set",
        "Sized",
        "str",
        "SupportsBytes",
        "SupportsComplex",
        "SupportsFloat",
        "SupportsIndex",
        "SupportsInt",
        "SupportsRound",
        "tuple",
        "Type",
        "TypeAlias",
        "TypeGuard",
        "TypeIs",
        "TypedDict",
        "Union",
        "Unpack",
        "object",
        "type",
    }
)


FORWARD_REF_LOWER_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


FORWARD_REF_TYPE_VARIABLES = frozenset({"K", "KT", "P", "R", "T", "V", "VT"})


FORWARD_REF_SECRET_TYPES = frozenset({"SecretBytes", "SecretStr"})


def _forward_ref_name_is_type(name: str, *, final: bool = True) -> bool:
    bare = name.lstrip("_")
    if (
        name in FORWARD_REF_BUILTINS
        or name in FORWARD_REF_SECRET_TYPES
        or bare in FORWARD_REF_TYPE_VARIABLES
    ):
        return True
    return not final and FORWARD_REF_LOWER_NAME_RE.fullmatch(name) is not None


def _forward_ref_dotted_name(node: ast.AST) -> tuple[str, ...] | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        parent = _forward_ref_dotted_name(node.value)
        if parent is None:
            return None
        return (*parent, node.attr)
    return None


def _forward_ref_expr_is_type(node: ast.AST) -> bool:
    """Recognize a narrow, syntax-only type expression for a quoted ref."""
    if isinstance(node, ast.Constant):
        if node.value is None or node.value is Ellipsis:
            return True
        if isinstance(node.value, str):
            return _forward_ref_string_is_type(node.value)
        return False
    if isinstance(node, (ast.Name, ast.Attribute)):
        dotted = _forward_ref_dotted_name(node)
        if dotted is None or not _forward_ref_name_is_type(dotted[-1]):
            return False
        return all(_forward_ref_name_is_type(part, final=False) for part in dotted[:-1])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _forward_ref_expr_is_type(node.left) and _forward_ref_expr_is_type(node.right)
    if isinstance(node, ast.Subscript):
        dotted = _forward_ref_dotted_name(node.value)
        if dotted is None or not _forward_ref_expr_is_type(node.value):
            return False
        name = dotted[-1]
        # Literal payloads and Annotated metadata are data, even when they are
        # embedded in a quoted annotation string.
        if name in {"Literal", "Annotated"}:
            return False
        items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        return bool(items) and all(_forward_ref_expr_is_type(item) for item in items)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_forward_ref_expr_is_type(item) for item in node.elts)
    return False


def _forward_ref_string_is_type(value: str) -> bool:
    try:
        parsed = ast.parse(value, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    return _forward_ref_expr_is_type(parsed.body)


def _credential_name_is_sensitive(name: str) -> bool:
    try:
        encoded = name.encode("utf-8", "surrogatepass")
    except UnicodeEncodeError:
        return False
    # Reuse the byte-level credential vocabulary used by the generic scanner.
    return CREDENTIAL_ASSIGNMENT_RE.fullmatch(encoded + b"=x") is not None


def _contains_quoted_credential_name(data: bytes) -> bool:
    for match in QUOTED_NAME_RE.finditer(data):
        try:
            name = match.group("name").decode("ascii")
        except UnicodeDecodeError:
            continue
        if _credential_name_is_sensitive(name):
            return True
    return False


def _physical_value_needs_continuation(raw: bytes) -> bool:
    """Return whether one physical value line proves it continues."""
    stack: list[int] = []
    pairs = {ord(")"): ord("("), ord("]"): ord("["), ord("}"): ord("{")}
    quote: int | None = None
    triple = False
    escaped = False
    visible_end = len(raw)
    index = 0
    while index < len(raw):
        current = raw[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif current == ord("\\"):
                escaped = True
            elif triple and raw[index:index + 3] == bytes([quote]) * 3:
                quote = None
                triple = False
                index += 2
            elif not triple and current == quote:
                quote = None
        elif current == ord("#"):
            visible_end = index
            break
        elif current in {ord('"'), ord("'")}:
            quote = current
            triple = raw[index:index + 3] == bytes([current]) * 3
            if triple:
                index += 2
        elif current in {ord("("), ord("["), ord("{")}:
            stack.append(current)
        elif current in pairs and stack and stack[-1] == pairs[current]:
            stack.pop()
        index += 1
    visible = raw[:visible_end].rstrip()
    terminal_assignment = re.search(rb"(?<![=])=(?!=)[ \t]*$", visible) is not None
    return quote is not None or bool(stack) or visible.endswith(b"\\") or terminal_assignment


def _line_has_indented_continuation(data: bytes, match_start: int, line_end: int) -> bool:
    """Recognize a structural key line followed by a deeper non-comment line."""
    line_start = data.rfind(b"\n", 0, match_start) + 1
    prefix = data[line_start:match_start]
    if prefix.strip():
        return False
    base_indent = len(prefix)
    cursor = line_end + (1 if line_end < len(data) and data[line_end:line_end + 1] == b"\n" else 0)
    while cursor < len(data):
        next_end = data.find(b"\n", cursor)
        next_end = len(data) if next_end < 0 else next_end
        line = data[cursor:next_end].rstrip(b"\r")
        stripped = line.lstrip(b" \t")
        if stripped and not stripped.startswith(b"#"):
            return len(line) - len(stripped) > base_indent
        cursor = next_end + (1 if next_end < len(data) else 0)
    return False


def source_regions(data: bytes, source_path: PurePosixPath | None):
    """Recognize explicit source context, never infer a language from a value."""
    suffix = source_path.suffix.lower() if source_path else ""
    if suffix in {".py", ".pyi", ".ts", ".tsx"}:
        yield 0, data, "python" if suffix in {".py", ".pyi"} else "typescript"
    elif source_path is None or suffix in {".md", ".markdown"}:
        # Consume every outer fence, including unknown languages. A Python
        # example nested inside another block is data, not a source region.
        fence = re.compile(rb"(?m)^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?$\n")
        cursor = 0
        while (opening := fence.search(data, cursor)) is not None:
            ticks = opening.group(1)
            closing = re.compile(rb"(?m)^ {0,3}" + ticks[:1] + rb"{" + str(len(ticks)).encode() + rb",}[ \t]*\r?$")
            end = closing.search(data, opening.end())
            if end is None:
                break
            info = opening.group(2).strip()
            if info in {b"python", b"py", b"typescript", b"ts"}:
                language = "python" if info in {b"python", b"py"} else "typescript"
                yield opening.end(), data[opening.end():end.start()], language
            cursor = end.end()


def credential_context(data: bytes, source_path: PurePosixPath | None):
    """Return proven Python contexts and literal spans for credential values.

    Python uses syntax only: parsing never imports or evaluates reviewed code.
    TypeScript is deliberately limited to primitive declarations and bounded
    standalone initializers; mixed or unsupported syntax keeps the conservative
    generic scanner or fails closed before a type exemption is recorded.
    """
    annotations: set[int] = set()
    values: list[tuple[int, int, bool]] = []
    literals: list[tuple[int, int, str]] = []
    for base, source, language in source_regions(data, source_path):
        if language == "typescript":
            field = re.compile(rb"[ \t]*(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:\?)?[ \t]*:[ \t]*(?:string|number|boolean|unknown|never)(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*[ \t]*[;,]?[ \t]*(?://[^\r\n]*)?(?:\r?\n)?")
            boundary = re.compile(rb"[ \t]*(?:(?:export[ \t]+)?(?:interface[ \t]+[A-Za-z_$][A-Za-z0-9_$]*|type[ \t]+[A-Za-z_$][A-Za-z0-9_$]*[ \t]*=)[ \t]*\{|\}[ \t]*;?|//[^\r\n]*|)[ \t]*(?:\r?\n)?")
            supported_field = re.compile(
                rb"[ \t]*(?:(?:public|private|protected|readonly|declare|static|abstract)"
                rb"[ \t]+)*(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:[?!])?[ \t]*:"
                rb"[ \t]*(?P<type>(?:string|number|boolean|unknown|never)"
                rb"(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*"
                rb"(?:[ \t]*\|)?)[ \t]*(?P<terminator>[;,])?"
                rb"[ \t]*(?://[^\r\n]*)?(?:\r?\n)?"
            )
            terminated_field = re.compile(
                rb"\b(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:[?!])?[ \t]*:"
                rb"[ \t]*(?P<type>(?:string|number|boolean|unknown|never)"
                rb"(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*)"
                rb"[ \t]*(?P<terminator>[;,])"
            )
            unsupported_field = re.compile(
                rb"[ \t]*(?:(?:public|private|protected|readonly|declare|static|abstract)"
                rb"[ \t]+)*(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:[?!])?[ \t]*:"
                rb"[ \t]*(?P<type>[^=;\r\n]+?)[ \t]*(?://[^\r\n]*)?(?:\r?\n)?"
            )
            supported_type_continuation = re.compile(
                rb"[ \t]*(?:\|[ \t]*)?(?:null|undefined)(?:[ \t]*\|)?"
                rb"[ \t]*(?://[^\r\n]*)?(?:\r?\n)?"
            )
            broad_type_continuation = re.compile(
                rb"[ \t]*(?:[|&][ \t]*)?[A-Za-z_$][^=;:{}\r\n]*"
                rb"[ \t]*(?://[^\r\n]*)?(?:\r?\n)?"
            )
            initializer_prefix = re.compile(rb"[ \t]*=(?!=|>)")
            complete_initializer = re.compile(
                rb"[ \t]*=(?!=|>)(?P<value>.*)(?P<terminator>;)"
                rb"[ \t]*(?:\r?\n)?"
            )
            inline_equals_prefix = re.compile(
                rb"\b(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)[ \t]*=(?!=|>)"
            )
            identifier_property_key = re.compile(
                rb"\b(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:[?!])?[ \t]*"
                rb"(?P<colon>:)"
            )
            arrow_parameter = re.compile(
                rb"\b(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)[ \t]*=>"
            )
            quoted_property_key = re.compile(
                rb"(?P<quote>[\"'])(?P<key>[A-Za-z0-9_.-]+)(?P=quote)"
                rb"[ \t]*(?P<colon>:)"
            )
            computed_property_key = re.compile(
                rb"\[[ \t]*(?P<quote>[\"'`])(?P<key>[A-Za-z0-9_.-]+)"
                rb"(?P=quote)[ \t]*\][ \t]*(?P<colon>:)"
            )
            computed_concatenated_property_key = re.compile(
                rb"\[[ \t]*(?P<expression>"
                rb"(?:\"[A-Za-z0-9_.-]*\"|'[A-Za-z0-9_.-]*'|`[A-Za-z0-9_.-]*`)"
                rb"(?:[ \t]*\+[ \t]*"
                rb"(?:\"[A-Za-z0-9_.-]*\"|'[A-Za-z0-9_.-]*'|`[A-Za-z0-9_.-]*`))+"
                rb")[ \t]*\][ \t]*(?P<colon>:)"
            )
            typed_property_prefix = re.compile(
                rb"[ \t]*(?P<type>(?:string|number|boolean|unknown|never)"
                rb"(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*)"
                rb"[ \t]*=(?!=|>)"
            )
            primitive_property_declaration = re.compile(
                rb"[ \t]*(?P<type>(?:string|number|boolean|unknown|never)"
                rb"(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*)"
                rb"[ \t]*(?P<terminator>[;,)\}])"
            )
            primitive_property_asi = re.compile(
                rb"[ \t]*(?P<type>(?:string|number|boolean|unknown|never)"
                rb"(?:[ \t]*\[\])?(?:[ \t]*\|[ \t]*(?:null|undefined))*)"
                rb"[ \t]*(?:\r?\n)?$"
            )
            binding_alias = re.compile(
                rb"[ \t]*(?P<alias>[A-Za-z_$][A-Za-z0-9_$]*)[ \t]*"
                rb"(?:(?P<assignment>=(?!=|>))|(?P<terminator>[;,)\}]))"
            )
            property_prefix = re.compile(
                rb"[ \t]*(?:(?:public|private|protected|readonly|declare|static|"
                rb"abstract|override|accessor)[ \t]+)*"
            )
            template_dynamic_reference = re.compile(
                rb"\$\{(?P<expression>[A-Za-z_$][A-Za-z0-9_$]*"
                rb"(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*(?:\(\))?)\}"
            )
            typescript_dynamic_reference = re.compile(
                rb"[A-Za-z_$][A-Za-z0-9_$]*"
                rb"(?:(?:\.[A-Za-z_$][A-Za-z0-9_$]*)+(?:\(\))?|\(\))"
            )

            def typescript_code_view(
                raw: bytes,
                *,
                mask_literals: bool = True,
                collect_literals: bool = False,
            ) -> bytes:
                """Blank TS comments and optionally literals without moving offsets."""
                view = bytearray(raw)
                length = len(raw)

                def blank(start: int, end: int) -> None:
                    if not mask_literals:
                        return
                    for position in range(start, end):
                        if raw[position] not in {ord("\r"), ord("\n")}:
                            view[position] = ord(" ")

                def skip_comment(start: int) -> tuple[int, bool]:
                    if raw[start:start + 2] == b"//":
                        end = raw.find(b"\n", start + 2)
                        return (length if end < 0 else end), True
                    end = raw.find(b"*/", start + 2)
                    return (length if end < 0 else end + 2), end >= 0

                def skip_string(start: int) -> tuple[int, bool]:
                    quote = raw[start]
                    position = start + 1
                    escaped = False
                    while position < length:
                        current = raw[position]
                        if escaped:
                            escaped = False
                        elif current == ord("\\"):
                            escaped = True
                        elif current == quote:
                            return position + 1, True
                        elif current == ord("\n"):
                            return position, False
                        position += 1
                    return length, False

                def skip_regex(start: int) -> tuple[int, bool]:
                    position = start + 1
                    escaped = False
                    in_class = False
                    while position < length:
                        current = raw[position]
                        if escaped:
                            escaped = False
                        elif current == ord("\\"):
                            escaped = True
                        elif current == ord("["):
                            in_class = True
                        elif current == ord("]") and in_class:
                            in_class = False
                        elif current == ord("/") and not in_class:
                            position += 1
                            while position < length and (
                                raw[position:position + 1].isalnum()
                                or raw[position] in {ord("_"), ord("$")}
                            ):
                                position += 1
                            return position, True
                        elif current in {ord("\r"), ord("\n")}:
                            return position, False
                        position += 1
                    return length, False

                def skip_template(start: int) -> tuple[int, bool]:
                    position = start + 1
                    escaped = False
                    while position < length:
                        current = raw[position]
                        if escaped:
                            escaped = False
                            position += 1
                            continue
                        if current == ord("\\"):
                            escaped = True
                            position += 1
                            continue
                        if current == ord("`"):
                            return position + 1, True
                        if raw[position:position + 2] == b"${":
                            position, closed = skip_interpolation(position + 2)
                            if not closed:
                                return position, False
                            continue
                        position += 1
                    return length, False

                def skip_interpolation(
                    start: int, *, expose: bool = False, mask_comments: bool = False
                ) -> tuple[int, bool]:
                    depth = 1
                    position = start
                    regex_allowed = True
                    pending_control_paren = False
                    pending_statement_body = False
                    paren_statement_bodies: list[bool] = []
                    brace_contexts: list[tuple[bool, bool]] = []
                    pending_construct_body: tuple[int, bool, bool] | None = None
                    pending_arrow_body = False
                    pending_method_body = False
                    possible_static_block = False
                    member_access = False
                    statement_start = False
                    possible_label = False
                    async_declaration_prefix = False
                    while position < length:
                        pair = raw[position:position + 2]
                        current = raw[position]
                        if pair in {b"//", b"/*"}:
                            comment_start = position
                            position, closed = skip_comment(position)
                            if not closed:
                                return position, False
                            if mask_comments:
                                for comment_position in range(comment_start, position):
                                    if raw[comment_position] not in {
                                        ord("\r"),
                                        ord("\n"),
                                    }:
                                        view[comment_position] = ord(" ")
                            continue
                        if current in {ord('"'), ord("'")}:
                            position, closed = skip_string(position)
                            if not closed:
                                return position, False
                            regex_allowed = False
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                            continue
                        if current == ord("`"):
                            literal_start = position
                            position, closed = skip_template(position)
                            if not closed:
                                return position, False
                            if expose:
                                expose_template(literal_start, position)
                            elif mask_comments:
                                mask_template_comments(literal_start, position)
                            regex_allowed = False
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                            continue
                        if current == ord("/"):
                            if regex_allowed:
                                position, closed = skip_regex(position)
                                if not closed:
                                    return position, False
                                regex_allowed = False
                            else:
                                if expose:
                                    view[position:position + (2 if pair == b"/=" else 1)] = (
                                        raw[position:position + (2 if pair == b"/=" else 1)]
                                    )
                                position += 2 if pair == b"/=" else 1
                                regex_allowed = True
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                            continue
                        if raw[position:position + 1].isalnum() or current in {
                            ord("_"),
                            ord("$"),
                        }:
                            token_start = position
                            position += 1
                            while position < length and (
                                raw[position:position + 1].isalnum()
                                or raw[position] in {ord("_"), ord("$")}
                            ):
                                position += 1
                            if expose:
                                view[token_start:position] = raw[token_start:position]
                            token = raw[token_start:position]
                            accessed_member = member_access
                            member_access = False
                            was_statement_start = statement_start
                            pending_method_body = False
                            regex_allowed = not accessed_member and token in {
                                b"await",
                                b"case",
                                b"delete",
                                b"do",
                                b"else",
                                b"in",
                                b"instanceof",
                                b"new",
                                b"of",
                                b"return",
                                b"throw",
                                b"typeof",
                                b"void",
                                b"yield",
                            }
                            if (
                                not accessed_member
                                and token
                                in {b"catch", b"for", b"if", b"switch", b"while", b"with"}
                            ):
                                pending_control_paren = True
                            elif token != b"await" or not pending_control_paren:
                                pending_control_paren = False
                            pending_statement_body = (
                                not accessed_member
                                and token in {b"catch", b"do", b"else", b"finally", b"try"}
                            )
                            if not accessed_member and token in {b"class", b"function"}:
                                declaration = (
                                    was_statement_start or async_declaration_prefix
                                )
                                pending_construct_body = (
                                    len(paren_statement_bodies),
                                    token == b"function",
                                    declaration,
                                )
                            async_declaration_prefix = (
                                not accessed_member
                                and token == b"async"
                                and was_statement_start
                            )
                            possible_label = (
                                not accessed_member
                                and was_statement_start
                                and token
                                not in {
                                    b"async",
                                    b"catch",
                                    b"class",
                                    b"do",
                                    b"else",
                                    b"finally",
                                    b"for",
                                    b"function",
                                    b"if",
                                    b"switch",
                                    b"try",
                                    b"while",
                                    b"with",
                                }
                            )
                            pending_arrow_body = False
                            possible_static_block = (
                                not accessed_member and token == b"static"
                            )
                            statement_start = False
                            continue
                        if current == ord("("):
                            if expose:
                                view[position] = current
                            paren_statement_bodies.append(pending_control_paren)
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            regex_allowed = True
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif current == ord("{"):
                            if expose:
                                view[position] = current
                            if (
                                pending_construct_body is not None
                                and pending_construct_body[0]
                                == len(paren_statement_bodies)
                            ):
                                _, contents_are_statements, close_allows_regex = (
                                    pending_construct_body
                                )
                                pending_construct_body = None
                            elif pending_arrow_body:
                                contents_are_statements = True
                                close_allows_regex = False
                            elif pending_statement_body or statement_start:
                                contents_are_statements = True
                                close_allows_regex = True
                            elif pending_method_body or possible_static_block:
                                contents_are_statements = True
                                close_allows_regex = False
                            else:
                                contents_are_statements = False
                                close_allows_regex = False
                            brace_contexts.append(
                                (contents_are_statements, close_allows_regex)
                            )
                            depth += 1
                            regex_allowed = True
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = contents_are_statements
                            possible_label = False
                            async_declaration_prefix = False
                        elif current == ord("}"):
                            depth -= 1
                            if depth == 0:
                                return position + 1, True
                            if expose:
                                view[position] = current
                            _, close_allows_regex = (
                                brace_contexts.pop()
                                if brace_contexts
                                else (False, False)
                            )
                            regex_allowed = close_allows_regex
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = close_allows_regex
                            possible_label = False
                            async_declaration_prefix = False
                        elif current == ord(")"):
                            if expose:
                                view[position] = current
                            regex_allowed = (
                                paren_statement_bodies.pop()
                                if paren_statement_bodies
                                else False
                            )
                            pending_statement_body = regex_allowed
                            pending_method_body = not regex_allowed
                            pending_control_paren = False
                            pending_arrow_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif current == ord("]"):
                            if expose:
                                view[position] = current
                            regex_allowed = False
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif pair == b"=>":
                            if expose:
                                view[position:position + 2] = pair
                            position += 2
                            regex_allowed = True
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = True
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                            continue
                        elif pair in {b"++", b"--"}:
                            if expose:
                                view[position:position + 2] = raw[position:position + 2]
                            position += 2
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                            continue
                        elif current == ord("."):
                            if expose:
                                view[position] = current
                            regex_allowed = False
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = True
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif current == ord(":"):
                            if expose:
                                view[position] = current
                            regex_allowed = True
                            pending_statement_body = possible_label
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif current in b"[,;=!?&|+-*%^~<>":
                            if expose:
                                view[position] = current
                            regex_allowed = True
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = current == ord(";")
                            possible_label = False
                            async_declaration_prefix = False
                        elif current not in b" \t\r\n":
                            if expose:
                                view[position] = current
                            regex_allowed = False
                            pending_control_paren = False
                            pending_statement_body = False
                            pending_arrow_body = False
                            pending_method_body = False
                            possible_static_block = False
                            member_access = False
                            statement_start = False
                            possible_label = False
                            async_declaration_prefix = False
                        elif expose:
                            view[position] = current
                        position += 1
                    return length, False

                def expose_template(start: int, end: int) -> None:
                    """Expose only `${...}` code from a masked template literal."""
                    position = start + 1
                    escaped = False
                    while position < end:
                        current = raw[position]
                        if escaped:
                            escaped = False
                            position += 1
                            continue
                        if current == ord("\\"):
                            escaped = True
                            position += 1
                            continue
                        if current == ord("`"):
                            return
                        if raw[position:position + 2] == b"${":
                            interpolation_end, closed = skip_interpolation(
                                position + 2, expose=True
                            )
                            if not closed or interpolation_end > end:
                                return
                            position = interpolation_end
                            continue
                        position += 1

                def mask_template_comments(start: int, end: int) -> None:
                    """Mask comments in `${...}` code while preserving literals."""
                    position = start + 1
                    escaped = False
                    while position < end:
                        current = raw[position]
                        if escaped:
                            escaped = False
                            position += 1
                            continue
                        if current == ord("\\"):
                            escaped = True
                            position += 1
                            continue
                        if current == ord("`"):
                            return
                        if raw[position:position + 2] == b"${":
                            interpolation_end, closed = skip_interpolation(
                                position + 2, mask_comments=True
                            )
                            if not closed or interpolation_end > end:
                                return
                            position = interpolation_end
                            continue
                        position += 1

                index = 0
                while index < length:
                    pair = raw[index:index + 2]
                    current = raw[index]
                    if pair in {b"//", b"/*"}:
                        end, _closed = skip_comment(index)
                        for position in range(index, end):
                            if raw[position] not in {ord("\r"), ord("\n")}:
                                view[position] = ord(" ")
                        index = end
                        continue
                    if current in {ord('"'), ord("'")}:
                        end, closed = skip_string(index)
                        blank(index, end)
                        if collect_literals:
                            literals.append(
                                (
                                    base + index,
                                    base + end,
                                    "typescript" if closed else "typescript-unclosed",
                                )
                            )
                        index = end if end > index else index + 1
                        continue
                    if current == ord("`"):
                        end, closed = skip_template(index)
                        blank(index, end)
                        if mask_literals and closed:
                            expose_template(index, end)
                        elif not mask_literals and closed:
                            mask_template_comments(index, end)
                        if collect_literals:
                            literals.append(
                                (
                                    base + index,
                                    base + end,
                                    "typescript" if closed else "typescript-unclosed",
                                )
                            )
                        index = end if end > index else index + 1
                        continue
                    index += 1
                return bytes(view)

            def add_trailing_comments(
                line: bytes,
                line_offset: int,
                start_offset: int,
                *,
                end_offset: int | None = None,
                strict: bool,
            ) -> None:
                trailing = line[start_offset:end_offset].rstrip(b"\r\n")
                cursor = 0
                while cursor < len(trailing):
                    while (
                        cursor < len(trailing)
                        and trailing[cursor] in {ord(" "), ord("\t")}
                    ):
                        cursor += 1
                    if cursor >= len(trailing):
                        break
                    marker = trailing[cursor:cursor + 2]
                    if marker not in {b"//", b"/*"}:
                        if strict:
                            raise EvidenceError(
                                "cannot safely redact an incomplete multiline credential value; "
                                "supply complete source in its declared language"
                            )
                        break
                    content_start = cursor + 2
                    if marker == b"//":
                        content_end = len(trailing)
                        cursor = len(trailing)
                    else:
                        content_end = trailing.find(b"*/", content_start)
                        if content_end < 0:
                            raise EvidenceError(
                                "cannot safely redact an incomplete multiline credential value; "
                                "supply complete source in its declared language"
                            )
                        cursor = content_end + 2
                    comment = trailing[content_start:content_end]
                    comment_left = len(comment) - len(comment.lstrip())
                    comment_value = comment[comment_left:].rstrip()
                    if comment_value and assignment_value_is_secret(comment_value):
                        value_start = (
                            base
                            + line_offset
                            + start_offset
                            + content_start
                            + comment_left
                        )
                        values.append(
                            (value_start, value_start + len(comment_value), True)
                        )

            def add_line_comments(line: bytes, line_offset: int) -> None:
                """Scan every same-line TS comment outside strings/templates."""
                visible = typescript_code_view(line, mask_literals=False)
                limit = len(line.rstrip(b"\r\n"))
                cursor = 0
                while cursor + 1 < limit:
                    marker = line[cursor:cursor + 2]
                    if (
                        marker not in {b"//", b"/*"}
                        or visible[cursor:cursor + 2] != b"  "
                    ):
                        cursor += 1
                        continue
                    content_start = cursor + 2
                    if marker == b"//":
                        content_end = limit
                        cursor = limit
                    else:
                        content_end = line.find(b"*/", content_start, limit)
                        if content_end < 0:
                            raise EvidenceError(
                                "cannot safely redact an incomplete multiline credential value; "
                                "supply complete source in its declared language"
                            )
                        cursor = content_end + 2
                    comment = line[content_start:content_end]
                    left = len(comment) - len(comment.lstrip())
                    candidate = comment[left:].rstrip()
                    if candidate and assignment_value_is_secret(candidate):
                        start = base + line_offset + content_start + left
                        values.append((start, start + len(candidate), True))

            def add_typescript_initializer(
                line: bytes,
                code_line: bytes,
                comment_line: bytes,
                line_offset: int,
                key_position: int,
                value_start: int,
                value_end: int,
                terminator_end: int,
            ) -> None:
                raw_value = line[value_start:value_end]
                left = len(raw_value) - len(raw_value.lstrip())
                candidate = raw_value[left:].rstrip()
                if not candidate or _physical_value_needs_continuation(candidate):
                    raise EvidenceError(
                        "cannot safely redact an incomplete multiline credential value; "
                        "supply complete source in its declared language"
                    )
                if b"/" in code_line[value_start:value_end]:
                    raise EvidenceError(
                        "cannot safely redact an unsupported TypeScript credential value; "
                        "use a bounded literal or dynamic reference"
                    )
                add_line_comments(line, line_offset)
                annotations.add(base + key_position)
                visible = comment_line[value_start:value_end]
                visible_left = len(visible) - len(visible.lstrip())
                visible_right = len(visible.rstrip())
                visible_candidate = visible[visible_left:visible_right]
                dynamic_reference = (
                    bool(visible_candidate)
                    and (
                        typescript_dynamic_reference.fullmatch(
                            visible_candidate
                        ) is not None
                        or visible_candidate.lower() == b"undefined"
                    )
                )
                template_reference = (
                    len(visible_candidate) >= 2
                    and visible_candidate.startswith(b"`")
                    and visible_candidate.endswith(b"`")
                    and template_dynamic_reference.fullmatch(
                        visible_candidate[1:-1].strip()
                    ) is not None
                )
                embedded_literal = (
                    not (
                        len(candidate) >= 2
                        and candidate[:1] == candidate[-1:]
                        and candidate[:1] in {b'"', b"'", b"`"}
                    )
                    and any(
                        marker in candidate for marker in (b'"', b"'", b"`")
                    )
                )
                unsupported_call = (
                    b"(" in visible_candidate or b")" in visible_candidate
                ) and not dynamic_reference
                if dynamic_reference or template_reference:
                    add_trailing_comments(
                        line,
                        line_offset,
                        value_start,
                        end_offset=value_start + visible_left,
                        strict=True,
                    )
                    add_trailing_comments(
                        line,
                        line_offset,
                        value_start + visible_right,
                        end_offset=value_end,
                        strict=True,
                    )
                elif (
                    embedded_literal
                    or unsupported_call
                    or assignment_value_is_secret(candidate)
                ):
                    # Calls with arguments can carry a literal credential. Keep
                    # only the closed zero-argument/reference forms recognized
                    # above; losing an opaque expression is safer than leaking it.
                    start = base + line_offset + value_start + left
                    values.append((start, start + len(candidate), True))
                add_trailing_comments(
                    line,
                    line_offset,
                    terminator_end,
                    strict=False,
                )

            def property_terminator(line: bytes, start: int) -> int | None:
                stack: list[int] = []
                pairs = {ord(")"): ord("("), ord("]"): ord("["), ord("}"): ord("{")}
                for position in range(start, len(line)):
                    current = line[position]
                    if current in {ord("("), ord("["), ord("{")}:
                        stack.append(current)
                    elif current in pairs:
                        if stack:
                            if stack[-1] != pairs[current]:
                                return None
                            stack.pop()
                        elif current in {ord(")"), ord("}")}:
                            return position
                        else:
                            return None
                    elif current == ord(",") and not stack:
                        return position
                return None

            def statement_terminator(line: bytes, start: int) -> int | None:
                stack: list[int] = []
                pairs = {ord(")"): ord("("), ord("]"): ord("["), ord("}"): ord("{")}
                for position in range(start, len(line)):
                    current = line[position]
                    if current in {ord("("), ord("["), ord("{")}:
                        stack.append(current)
                    elif current in pairs:
                        if not stack or stack[-1] != pairs[current]:
                            return None
                        stack.pop()
                    elif current == ord(";") and not stack:
                        return position
                return None

            def destructuring_context(line: bytes, key_start: int) -> bool:
                openings: list[int] = []
                for position, current in enumerate(line[:key_start]):
                    if current == ord("{"):
                        openings.append(position)
                    elif current == ord("}") and openings:
                        openings.pop()
                for opening in openings:
                    prefix = line[:opening].rstrip()
                    if re.search(rb"\b(?:const|let|var)[ \t]*$", prefix):
                        return True
                    if re.search(
                        rb"\b(?:function|constructor|catch)\b[^;{}]*\([^()]*$",
                        prefix,
                    ):
                        return True
                    depth = 0
                    closing = None
                    for position in range(opening, len(line)):
                        if line[position] == ord("{"):
                            depth += 1
                        elif line[position] == ord("}"):
                            depth -= 1
                            if depth == 0:
                                closing = position
                                break
                    if closing is None:
                        continue
                    suffix = line[closing + 1:].lstrip()
                    if prefix.endswith(b"(") and (
                        re.match(rb"\)[ \t]*=>", suffix)
                        or re.match(rb"\)[ \t]*\{", suffix)
                    ):
                        return True
                    if suffix.startswith(b"="):
                        return True
                return False

            lines = source.splitlines(keepends=True)
            code_source = typescript_code_view(source, collect_literals=True)
            comment_source = typescript_code_view(source, mask_literals=False)
            multiline_key_patterns = (
                re.compile(
                    rb"(?P<quote>[\"'])(?P<key>[A-Za-z0-9_.-]+)(?P=quote)"
                    rb"(?P<gap>[ \t\r\n]+)(?P<colon>:)"
                ),
                re.compile(
                    rb"\[[ \t]*(?P<quote>[\"'`])(?P<key>[A-Za-z0-9_.-]+)"
                    rb"(?P=quote)[ \t]*\](?P<gap>[ \t\r\n]+)(?P<colon>:)"
                ),
                re.compile(
                    rb"\b(?P<key>[A-Za-z_$][A-Za-z0-9_$]*)(?:[?!])?"
                    rb"(?P<gap>[ \t\r\n]+)(?P<colon>:)"
                ),
            )
            for multiline_key_pattern in multiline_key_patterns:
                for multiline_key in multiline_key_pattern.finditer(comment_source):
                    if b"\n" not in multiline_key.group("gap"):
                        continue
                    try:
                        key = multiline_key.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    colon = multiline_key.start("colon")
                    if (
                        _credential_name_is_sensitive(key)
                        and code_source[colon:colon + 1] == b":"
                    ):
                        raise EvidenceError(
                            "cannot safely redact an incomplete TypeScript credential property; "
                            "keep the credential key and colon on one physical line"
                        )
            multiline_concatenated_key = re.compile(
                rb"\[[ \t\r\n]*(?P<expression>"
                rb"(?:\"[A-Za-z0-9_.-]*\"|'[A-Za-z0-9_.-]*'|`[A-Za-z0-9_.-]*`)"
                rb"(?:[ \t\r\n]*\+[ \t\r\n]*"
                rb"(?:\"[A-Za-z0-9_.-]*\"|'[A-Za-z0-9_.-]*'|`[A-Za-z0-9_.-]*`))+"
                rb")[ \t\r\n]*\][ \t\r\n]*(?P<colon>:)"
            )
            for concatenated_key in multiline_concatenated_key.finditer(
                comment_source
            ):
                expression = concatenated_key.group("expression")
                if b"\n" not in expression:
                    continue
                fragments = re.findall(
                    rb"[\"'`]([A-Za-z0-9_.-]*)[\"'`]", expression
                )
                try:
                    key = b"".join(fragments).decode("ascii")
                except UnicodeDecodeError:
                    key = ""
                colon = concatenated_key.start("colon")
                if (
                    _credential_name_is_sensitive(key)
                    and code_source[colon:colon + 1] == b":"
                ):
                    raise EvidenceError(
                        "cannot safely redact an incomplete TypeScript credential property; "
                        "keep a concatenated credential key on one physical line"
                    )
            code_lines = code_source.splitlines(keepends=True)
            comment_lines = comment_source.splitlines(keepends=True)
            offsets: list[int] = []
            cursor = 0
            for line in lines:
                offsets.append(cursor)
                cursor += len(line)
            pending: tuple[str, int, re.Match[bytes]] | None = None
            for index, (line, code_line, comment_line) in enumerate(
                zip(lines, code_lines, comment_lines)
            ):
                code_initializer = initializer_prefix.match(code_line)
                raw_initializer = initializer_prefix.match(line)
                if pending is not None and (
                    code_initializer is not None or raw_initializer is not None
                ):
                    kind, declaration_index, declaration = pending
                    initializer = complete_initializer.fullmatch(code_line)
                    if kind != "supported" or initializer is None:
                        raise EvidenceError(
                            "cannot safely redact an incomplete multiline credential value; "
                            "supply complete source in its declared language"
                        )
                    add_typescript_initializer(
                        line,
                        code_line,
                        comment_line,
                        offsets[index],
                        offsets[declaration_index] + declaration.start("key"),
                        initializer.start("value"),
                        initializer.start("terminator"),
                        initializer.end("terminator"),
                    )
                    pending = None
                    continue

                if pending is not None:
                    if not code_line.strip():
                        if line.strip():
                            raise EvidenceError(
                                "cannot safely redact an incomplete multiline credential value; "
                                "supply complete source in its declared language"
                            )
                        continue
                    kind, declaration_index, previous_declaration = pending
                    if kind == "masked":
                        pending = None
                    elif supported_type_continuation.fullmatch(code_line):
                        continue
                    elif broad_type_continuation.fullmatch(code_line):
                        pending = (
                            "unsupported",
                            declaration_index,
                            previous_declaration,
                        )
                        continue
                    else:
                        unsafe_continuation = re.match(
                            rb"[ \t]*[\"'`([.{<+*/%?:&|^!~>,\-]",
                            comment_line,
                        )
                        if kind == "supported" and unsafe_continuation is None:
                            annotations.add(
                                base
                                + offsets[declaration_index]
                                + previous_declaration.start("key")
                            )
                        elif unsafe_continuation is not None:
                            raise EvidenceError(
                                "cannot safely redact an incomplete multiline credential value; "
                                "supply complete source in its declared language"
                            )
                        pending = None

                for parameter in arrow_parameter.finditer(code_line):
                    try:
                        key = parameter.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    if _credential_name_is_sensitive(key):
                        annotations.add(
                            base + offsets[index] + parameter.start("key")
                        )

                handled_initializer = False
                property_colons: set[int] = set()
                for key_pattern, key_line, key_kind in (
                    (
                        computed_concatenated_property_key,
                        comment_line,
                        "computed-concatenated",
                    ),
                    (computed_property_key, comment_line, "computed"),
                    (quoted_property_key, comment_line, "quoted"),
                    (identifier_property_key, code_line, "identifier"),
                ):
                    for property_key in key_pattern.finditer(key_line):
                        if key_kind == "identifier" and (
                            supported_field.fullmatch(code_line) is not None
                            or unsupported_field.fullmatch(line) is not None
                        ):
                            continue
                        colon = property_key.start("colon")
                        key_start = property_key.start()
                        prefix = code_line[:key_start]
                        prefix_boundary = max(
                            prefix.rfind(marker)
                            for marker in (b"{", b";", b"(", b",")
                        )
                        local_prefix = prefix[prefix_boundary + 1:]
                        if (
                            colon in property_colons
                            or code_line[colon:colon + 1] != b":"
                            or property_prefix.fullmatch(local_prefix) is None
                        ):
                            continue
                        try:
                            if key_kind == "computed-concatenated":
                                fragments = re.findall(
                                    rb"[\"'`]([A-Za-z0-9_.-]*)[\"'`]",
                                    property_key.group("expression"),
                                )
                                key = b"".join(fragments).decode("ascii")
                            else:
                                key = property_key.group("key").decode("ascii")
                        except UnicodeDecodeError:
                            key = ""
                        key_position = (
                            property_key.start("expression")
                            if key_kind == "computed-concatenated"
                            else property_key.start("key")
                        )
                        if not _credential_name_is_sensitive(key):
                            continue
                        value_start = colon + 1
                        typed = typed_property_prefix.match(code_line, value_start)
                        if typed is not None:
                            typed_boundaries = [
                                position
                                for position in (
                                    statement_terminator(code_line, typed.end()),
                                    property_terminator(code_line, typed.end()),
                                )
                                if position is not None
                            ]
                            if not typed_boundaries:
                                raise EvidenceError(
                                    "cannot safely redact an incomplete TypeScript credential property; "
                                    "supply a complete single-line value"
                                )
                            terminator = min(typed_boundaries)
                            add_typescript_initializer(
                                line,
                                code_line,
                                comment_line,
                                offsets[index],
                                offsets[index] + key_position,
                                typed.end(),
                                terminator,
                                terminator + 1,
                            )
                        else:
                            declaration = primitive_property_declaration.match(
                                code_line, value_start
                            )
                            asi_declaration = primitive_property_asi.match(
                                code_line, value_start
                            )
                            alias = binding_alias.match(code_line, value_start)
                            if declaration is not None:
                                annotations.add(
                                    base
                                    + offsets[index]
                                    + key_position
                                )
                                add_line_comments(line, offsets[index])
                            elif asi_declaration is not None:
                                annotations.add(
                                    base
                                    + offsets[index]
                                    + key_position
                                )
                                add_line_comments(line, offsets[index])
                            elif alias is not None:
                                assignment = alias.group("assignment")
                                if assignment is None:
                                    if destructuring_context(
                                        code_line, property_key.start()
                                    ):
                                        annotations.add(
                                            base
                                            + offsets[index]
                                            + key_position
                                        )
                                        add_line_comments(line, offsets[index])
                                    else:
                                        terminator = alias.start("terminator")
                                        add_typescript_initializer(
                                            line,
                                            code_line,
                                            comment_line,
                                            offsets[index],
                                            offsets[index]
                                            + key_position,
                                            value_start,
                                            terminator,
                                            terminator + 1,
                                        )
                                else:
                                    alias_value_start = alias.end("assignment")
                                    alias_boundaries = [
                                        position
                                        for position in (
                                            statement_terminator(
                                                code_line, alias_value_start
                                            ),
                                            property_terminator(
                                                code_line, alias_value_start
                                            ),
                                        )
                                        if position is not None
                                    ]
                                    if not alias_boundaries:
                                        raise EvidenceError(
                                            "cannot safely redact an incomplete TypeScript credential property; "
                                            "supply a complete single-line value"
                                        )
                                    terminator = min(alias_boundaries)
                                    add_typescript_initializer(
                                        line,
                                        code_line,
                                        comment_line,
                                        offsets[index],
                                        offsets[index]
                                        + key_position,
                                        alias_value_start,
                                        terminator,
                                        terminator + 1,
                                    )
                            else:
                                property_end = property_terminator(
                                    code_line, value_start
                                )
                                statement_end = statement_terminator(
                                    code_line, value_start
                                )
                                boundaries = [
                                    position
                                    for position in (property_end, statement_end)
                                    if position is not None
                                ]
                                if not boundaries:
                                    raise EvidenceError(
                                        "cannot safely redact an incomplete TypeScript credential property; "
                                        "supply a complete single-line value"
                                    )
                                terminator = min(boundaries)
                                add_typescript_initializer(
                                    line,
                                    code_line,
                                    comment_line,
                                    offsets[index],
                                    offsets[index] + key_position,
                                    value_start,
                                    terminator,
                                    terminator + 1,
                                )
                        property_colons.add(colon)
                        handled_initializer = True

                for initializer in inline_equals_prefix.finditer(code_line):
                    try:
                        key = initializer.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    if not _credential_name_is_sensitive(key):
                        continue
                    value_start = initializer.end()
                    boundaries = [
                        position
                        for position in (
                            statement_terminator(code_line, value_start),
                            property_terminator(code_line, value_start),
                        )
                        if position is not None
                    ]
                    if not boundaries:
                        continue
                    terminator = min(boundaries)
                    add_typescript_initializer(
                        line,
                        code_line,
                        comment_line,
                        offsets[index],
                        offsets[index] + initializer.start("key"),
                        value_start,
                        terminator,
                        terminator + 1,
                    )
                    handled_initializer = True
                if handled_initializer:
                    continue

                handled_terminated = False
                for terminated in terminated_field.finditer(code_line):
                    try:
                        key = terminated.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    if not _credential_name_is_sensitive(key):
                        continue
                    add_line_comments(line, offsets[index])
                    annotations.add(
                        base + offsets[index] + terminated.start("key")
                    )
                    add_trailing_comments(
                        line,
                        offsets[index],
                        terminated.end("type"),
                        end_offset=terminated.start("terminator"),
                        strict=True,
                    )
                    add_trailing_comments(
                        line,
                        offsets[index],
                        terminated.end("terminator"),
                        strict=False,
                    )
                    handled_terminated = True
                if handled_terminated:
                    continue

                declaration = supported_field.fullmatch(code_line)
                if declaration is not None:
                    try:
                        key = declaration.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    if _credential_name_is_sensitive(key):
                        add_line_comments(line, offsets[index])
                        terminator = declaration.group("terminator")
                        if terminator is not None:
                            annotations.add(
                                base + offsets[index] + declaration.start("key")
                            )
                            add_trailing_comments(
                                line,
                                offsets[index],
                                declaration.end("type"),
                                end_offset=declaration.start("terminator"),
                                strict=True,
                            )
                            add_trailing_comments(
                                line,
                                offsets[index],
                                declaration.end("terminator"),
                                strict=False,
                            )
                            pending = None
                            continue
                        add_trailing_comments(
                            line,
                            offsets[index],
                            declaration.end("type"),
                            strict=False,
                        )
                        pending = ("supported", index, declaration)
                        continue
                raw_declaration = unsupported_field.fullmatch(line)
                if raw_declaration is not None:
                    try:
                        key = raw_declaration.group("key").decode("ascii")
                    except UnicodeDecodeError:
                        key = ""
                    if _credential_name_is_sensitive(key):
                        add_line_comments(line, offsets[index])
                        pending = (
                            "unsupported" if code_line.strip() else "masked",
                            index,
                            raw_declaration,
                        )
                        continue
            offset = base
            proven: set[int] = set()
            for line in source.splitlines(keepends=True):
                match = field.fullmatch(line)
                if match:
                    proven.add(offset + match.start("key"))
                elif not boundary.fullmatch(line):
                    break
                offset += len(line)
            else:
                annotations.update(proven)
            property_gap = (
                rb"(?:[ \t\r\n]|/\*[^*]*(?:\*(?!/)[^*]*)*\*/|"
                rb"//[^\r\n]*(?:\r?\n|$))*"
            )
            property_value = (
                rb"(?P<value>\"(?:\\.|[^\"\\\r\n])*\"|"
                rb"'(?:\\.|[^'\\\r\n])*'|`(?:\\.|[^`\\\r\n])*`)"
            )
            static_key_content = (
                rb"(?:[A-Za-z0-9_.-]|\\(?:x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|"
                rb"u\{[0-9A-Fa-f]{1,6}\}|[\\\"'`bfnrtv0]))*"
            )
            static_quoted_key = (
                rb"(?:\"" + static_key_content + rb"\"|'" + static_key_content + rb"')"
            )
            static_computed_key = (
                rb"(?:" + static_quoted_key + rb"|`" + static_key_content + rb"`)"
            )

            def decode_static_key_literal(raw_literal: bytes) -> str:
                try:
                    value = raw_literal[1:-1].decode("ascii")
                except UnicodeDecodeError:
                    return ""
                simple_escapes = {
                    "0": "\0",
                    "b": "\b",
                    "f": "\f",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                    "v": "\v",
                }
                output: list[str] = []
                position = 0
                while position < len(value):
                    if value[position] != "\\":
                        output.append(value[position])
                        position += 1
                        continue
                    if position + 1 >= len(value):
                        return ""
                    marker = value[position + 1]
                    if marker == "x" and position + 3 < len(value):
                        output.append(chr(int(value[position + 2:position + 4], 16)))
                        position += 4
                    elif marker == "u" and value[position + 2:position + 3] == "{":
                        closing = value.find("}", position + 3)
                        if closing < 0:
                            return ""
                        output.append(chr(int(value[position + 3:closing], 16)))
                        position = closing + 1
                    elif marker == "u" and position + 5 < len(value):
                        output.append(chr(int(value[position + 2:position + 6], 16)))
                        position += 6
                    else:
                        output.append(simple_escapes.get(marker, marker))
                        position += 2
                return "".join(output)

            raw_property_patterns = (
                re.compile(
                    rb"(?P<property_prefix>[{,])"
                    + property_gap
                    + rb"(?P<key_literal>"
                    + static_quoted_key
                    + rb")"
                    + property_gap
                    + rb":"
                    + property_gap
                    + property_value
                ),
                re.compile(
                    rb"(?P<property_prefix>[{,])"
                    + property_gap
                    + rb"\["
                    + property_gap
                    + rb"(?P<key_literal>"
                    + static_computed_key
                    + rb")"
                    + property_gap
                    + rb"\]"
                    + property_gap
                    + rb":"
                    + property_gap
                    + property_value
                ),
                re.compile(
                    rb"(?P<property_prefix>[{,])"
                    + property_gap
                    + rb"\["
                    + property_gap
                    + rb"(?P<expression>"
                    + static_computed_key
                    + rb"(?:"
                    + property_gap
                    + rb"\+"
                    + property_gap
                    + static_computed_key
                    + rb")+"
                    + rb")"
                    + property_gap
                    + rb"\]"
                    + property_gap
                    + rb":"
                    + property_gap
                    + property_value
                ),
            )
            for raw_property_pattern in raw_property_patterns:
                for raw_property in raw_property_pattern.finditer(source):
                    if "expression" in raw_property.re.groupindex:
                        fragments = [
                            decode_static_key_literal(fragment.group(0))
                            for fragment in re.finditer(
                                static_computed_key,
                                raw_property.group("expression"),
                            )
                        ]
                        key = "".join(fragments)
                    else:
                        key = decode_static_key_literal(
                            raw_property.group("key_literal")
                        )
                    raw_value = raw_property.group("value")
                    if (
                        _credential_name_is_sensitive(key)
                        and assignment_value_is_secret(raw_value)
                    ):
                        literals.append(
                            (
                                base + raw_property.start("value"),
                                base + raw_property.end("value"),
                                "typescript-fallback",
                            )
                        )
            continue
        try:
            tree = ast.parse(source.decode("utf-8"))
        except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError):
            if (
                CREDENTIAL_ASSIGNMENT_RE.search(source)
                or _contains_quoted_credential_name(source)
            ):
                raise EvidenceError(
                    "cannot safely classify a Python credential annotation; "
                    "supply valid source"
                )
            continue
        starts = [0]
        for line in source.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))

        def span(node: ast.AST) -> tuple[int, int]:
            return (base + starts[node.lineno - 1] + node.col_offset,
                    base + starts[node.end_lineno - 1] + node.end_col_offset)

        def target_name(target: ast.AST) -> str | None:
            if isinstance(target, ast.Name):
                return target.id
            if isinstance(target, ast.Attribute):
                return target.attr
            if isinstance(target, ast.arg):
                return target.arg
            if isinstance(target, ast.Subscript):
                return static_string(target.slice) or dynamic_credential_name(target.slice)
            return None

        def static_string(node: ast.AST) -> str | None:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.JoinedStr) and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str)
                for item in node.values
            ):
                return "".join(item.value for item in node.values)
            return None

        def dynamic_credential_name(node: ast.AST) -> str | None:
            """Return a sensitive static fragment from an interpolated key."""
            if static_string(node) is not None:
                return None

            def sensitive_fragment(value: str) -> str | None:
                normalized = re.sub(r"%\([^)]+\)[#0+\- .0-9]*[A-Za-z]", "", value)
                normalized = re.sub(r"%[#0+\- .0-9]*[A-Za-z]", "", normalized)
                normalized = re.sub(r"\{[^{}]*\}", "", normalized)
                for token in re.findall(r"[A-Za-z0-9_.-]+", normalized):
                    parts = [part for part in re.split(r"[._-]+", token) if part]
                    for begin in range(len(parts)):
                        for finish in range(begin + 1, len(parts) + 1):
                            candidate = "_".join(parts[begin:finish])
                            if _credential_name_is_sensitive(candidate):
                                return candidate
                return None

            strings: list[str] = []
            expression_names: list[str] = []
            for item in ast.walk(node):
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    strings.append(item.value)
                elif isinstance(item, ast.Name):
                    expression_names.append(item.id)
                elif isinstance(item, ast.Attribute):
                    expression_names.append(item.attr)
            for value in (*strings, "".join(strings)):
                if name := sensitive_fragment(value):
                    return name
            for name in expression_names:
                if _credential_name_is_sensitive(name):
                    return name
            return None

        def target_nodes(target: ast.AST):
            if isinstance(target, (ast.Tuple, ast.List)):
                for child in target.elts:
                    yield from target_nodes(child)
            elif isinstance(target, ast.Starred):
                yield from target_nodes(target.value)
            else:
                yield target

        def mark_name(name: str, start: int, end: int, *, search_start: int | None = None):
            if not _credential_name_is_sensitive(name):
                return
            line_end = data.find(b"\n", start)
            line_end = len(data) if line_end < 0 else line_end
            cursor = start if search_start is None else search_start
            while (match := CREDENTIAL_ASSIGNMENT_RE.search(data, cursor, line_end)) is not None:
                try:
                    key = match.group("key").decode("utf-8")
                except UnicodeDecodeError:
                    key = ""
                expected = name.casefold()
                actual = key.casefold()
                if (
                    (actual == expected or actual.endswith("." + expected))
                    and match.start() <= end
                ):
                    annotations.add(match.start())
                    return
                cursor = match.end()

        def mark_context(target: ast.AST):
            name = target_name(target)
            if name is None:
                return
            start, end = span(target)
            mark_name(name, start, end)

        def add_annotation_literals(node: ast.AST, *, type_position: bool = True):
            if isinstance(node, ast.JoinedStr):
                values.append((*span(node), True))
                return
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bytes):
                    values.append((*span(node), True))
                elif isinstance(node.value, str):
                    literal = node.value.encode("utf-8", "surrogatepass")
                    safe_type = type_position and _forward_ref_string_is_type(node.value)
                    if not safe_type:
                        values.append((*span(node), assignment_value_is_secret(b'"' + literal + b'"')))
                return
            if isinstance(node, ast.Subscript):
                name = node.value.attr if isinstance(node.value, ast.Attribute) else node.value.id if isinstance(node.value, ast.Name) else ""
                items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                for index, item in enumerate(items):
                    if name == "Literal":
                        child_type_position = False
                    elif name == "Annotated":
                        child_type_position = index == 0
                    else:
                        child_type_position = type_position
                    add_annotation_literals(item, type_position=child_type_position)
                return
            if isinstance(node, (ast.Call, ast.Dict, ast.List, ast.Set, ast.Starred)):
                for child in ast.iter_child_nodes(node):
                    add_annotation_literals(child, type_position=False)
                return
            for child in ast.iter_child_nodes(node):
                add_annotation_literals(child, type_position=type_position)

        def add_value_literals(node: ast.AST) -> tuple[bool, bool]:
            """Collect string literals, skipping lookup keys, and report coverage."""
            saw_literal = False
            secret_literal = False

            def visit(candidate: ast.AST):
                nonlocal saw_literal, secret_literal
                if isinstance(candidate, ast.JoinedStr):
                    index = 0
                    while index < len(candidate.values):
                        child = candidate.values[index]
                        next_child = (
                            candidate.values[index + 1]
                            if index + 1 < len(candidate.values)
                            else None
                        )
                        if (
                            isinstance(child, ast.Constant)
                            and isinstance(child.value, str)
                            and isinstance(next_child, ast.FormattedValue)
                        ):
                            value_start, value_end = span(next_child.value)
                            expression = data[value_start:value_end].decode(
                                "utf-8", "surrogatepass"
                            )
                            debug_suffix = re.search(
                                re.escape(expression) + r"\s*=\s*$", child.value
                            )
                            if debug_suffix is not None:
                                prefix = child.value[:debug_suffix.start()]
                                if prefix:
                                    saw_literal = True
                                    secret_literal |= assignment_value_is_secret(
                                        b'"'
                                        + prefix.encode("utf-8", "surrogatepass")
                                        + b'"'
                                    )
                                visit(next_child)
                                index += 2
                                continue
                        visit(child)
                        index += 1
                    return
                if isinstance(candidate, ast.FormattedValue):
                    # Width, precision, and conversion syntax describe how a
                    # runtime reference is rendered; they are not credential
                    # literals. The formatted expression itself remains scanned.
                    visit(candidate.value)
                    if candidate.format_spec is not None:
                        normalized_spec: list[str] = []
                        static_spec: list[str] = []
                        for child in candidate.format_spec.values:
                            if isinstance(child, ast.FormattedValue):
                                visit(child)
                                normalized_spec.append("1")
                            elif (
                                isinstance(child, ast.Constant)
                                and isinstance(child.value, str)
                            ):
                                normalized_spec.append(child.value)
                                static_spec.append(child.value)
                        if (
                            static_spec
                            and FORMAT_SPEC_SYNTAX_RE.fullmatch(
                                "".join(normalized_spec)
                            )
                            is None
                        ):
                            saw_literal = True
                            secret_literal |= assignment_value_is_secret(
                                b'"'
                                + "".join(static_spec).encode(
                                    "utf-8", "surrogatepass"
                                )
                                + b'"'
                            )
                    return
                if isinstance(candidate, ast.Constant):
                    if isinstance(candidate.value, (str, bytes)):
                        saw_literal = True
                        literal = (
                            candidate.value.encode("utf-8", "surrogatepass")
                            if isinstance(candidate.value, str)
                            else candidate.value
                        )
                        secret = assignment_value_is_secret(b'"' + literal + b'"')
                        secret_literal |= secret
                    return
                if isinstance(candidate, ast.Dict):
                    for child in (*candidate.keys, *candidate.values):
                        if child is not None:
                            visit(child)
                    return
                if isinstance(candidate, ast.Subscript):
                    # A string used as a lookup key is a reference, not a value.
                    visit(candidate.value)
                    return
                for child in ast.iter_child_nodes(candidate):
                    visit(child)

            visit(node)
            return saw_literal, secret_literal

        def add_value(node: ast.AST | None):
            if node is None:
                return
            saw_literal, secret_literal = add_value_literals(node)
            if secret_literal:
                values.append((*span(node), True))
                return
            if saw_literal:
                return
            try:
                ast.literal_eval(node)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                # A parsed expression without an embedded literal is a runtime
                # reference or computation, not a credential value in evidence.
                return
            begin, end = span(node)
            raw = data[begin:end]
            if assignment_value_is_secret(raw):
                values.append((begin, end, True))

        def add(target: ast.AST, annotation: ast.AST | None, value: ast.AST | None):
            if target_name(target) is None or not _credential_name_is_sensitive(target_name(target) or ""):
                return
            mark_context(target)
            if annotation is not None:
                add_annotation_literals(annotation)
            add_value(value)

        def sensitive_targets(node: ast.AST) -> list[ast.AST]:
            targets: list[ast.AST] = []
            for candidate in ast.walk(node):
                name = target_name(candidate)
                if name is not None and _credential_name_is_sensitive(name):
                    targets.append(candidate)
            return targets

        def add_comparison(left: ast.AST, right: ast.AST):
            left_targets = sensitive_targets(left)
            right_targets = sensitive_targets(right)
            for target in (*left_targets, *right_targets):
                mark_context(target)
            if left_targets:
                add_value(right)
            if right_targets:
                add_value(left)

        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr) or (
                isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
            ):
                literals.append((*span(node), "python"))
            if isinstance(node, ast.FormattedValue):
                for target in sensitive_targets(node.value):
                    mark_context(target)
            if isinstance(node, ast.AnnAssign):
                add(node.target, node.annotation, node.value)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    for child in target_nodes(target):
                        add(child, None, node.value)
            elif isinstance(node, (ast.AugAssign, ast.NamedExpr)):
                add(node.target, None, node.value)
            elif isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                for left, right in zip(operands, operands[1:]):
                    add_comparison(left, right)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                args = node.args.posonlyargs + node.args.args
                defaults = [None] * (len(args) - len(node.args.defaults)) + node.args.defaults
                for arg, default in zip(args + node.args.kwonlyargs, defaults + node.args.kw_defaults):
                    add(arg, arg.annotation, default)
                for arg in (node.args.vararg, node.args.kwarg):
                    if arg is not None:
                        add(arg, arg.annotation, None)
            elif isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg is None or not _credential_name_is_sensitive(keyword.arg):
                        continue
                    keyword_start, _ = span(keyword)
                    value_start, _ = span(keyword.value)
                    mark_name(keyword.arg, keyword_start, value_start)
                    add_value(keyword.value)
            elif isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    name = (
                        static_string(key) or dynamic_credential_name(key)
                        if key is not None
                        else None
                    )
                    if name is not None and _credential_name_is_sensitive(name):
                        add_value(value)
            elif isinstance(node, ast.DictComp):
                name = static_string(node.key) or dynamic_credential_name(node.key)
                if name is not None and _credential_name_is_sensitive(name):
                    add_value(node.value)
    return annotations, values, literals


def credential_spans(data: bytes, source_path: PurePosixPath | None):
    # An encoded form key can be the first unquoted field in a body. Generic
    # assignment parsing cannot establish its value or aliases, so withhold.
    for form_key in _UNQUOTED_ENCODED_FORM_KEY_RE.finditer(data):
        name = form_key.group("name")
        if b"%" in name and _form_name_is_sensitive(name, diff_line=0):
            raise EvidenceError("cannot safely classify an unquoted encoded credential field")
    # Escaped quoted keys and backtick keys are not covered by the generic
    # assignment parser. Refuse this content shape rather than treating an
    # encoded credential name and its value as unrelated harmless text.
    ambiguous_key = re.compile(
        rb'''(?m)(?:^[+ -]?[ \t]*|[,{][ \t]*)'''
        rb'''(?:(?P<quoted>"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*')'''
        rb'''|(?P<template>`(?:[^`\\\r\n]|\\.)*`)[ \t]*:)'''
    )

    def followed_by_colon(start: int) -> bool:
        cursor = start
        limit = min(len(data), start + 2048)
        while cursor < limit:
            if data[cursor] in b" \t\r\n":
                cursor += 1
            elif data.startswith(b"//", cursor):
                newline = data.find(b"\n", cursor)
                if newline < 0:
                    return False
                cursor = newline + 1
            elif data.startswith(b"/*", cursor):
                close = data.find(b"*/", cursor + 2)
                if close < 0:
                    raise EvidenceError("cannot classify an unterminated object-key comment")
                cursor = close + 2
            elif (source_path is None and data[cursor] in b"+-"
                  and (cursor == 0 or data[cursor - 1] in b"\r\n")):
                # Git hunk lines retain their one-byte diff prefix.
                cursor += 1
            elif data[cursor] == ord("?"):
                cursor += 1
            else:
                return data[cursor] == ord(":")
        if cursor < len(data):
            raise EvidenceError("object-key boundary exceeds the content limit")
        return False

    for candidate in ambiguous_key.finditer(data):
        quoted = candidate.group("quoted")
        if quoted is not None and not followed_by_colon(candidate.end()):
            # This pass classifies object keys, not ordinary string literals.
            # Establish the key boundary before decoding language-specific
            # escapes; the remaining credential scanners still inspect values.
            continue
        if quoted is None:
            template = candidate.group("template")
            if b"${" in template or b"\\" in template:
                raise EvidenceError("cannot safely classify a dynamic template object key")
            name = template[1:-1].decode("utf-8", "replace")
        elif b"\\" in quoted:
            try:
                name = ast.literal_eval(quoted.decode("utf-8"))
            except (ValueError, SyntaxError, UnicodeError):
                raise EvidenceError("cannot safely classify an escaped object key") from None
            if not isinstance(name, str) or "\\" in name:
                raise EvidenceError("cannot safely classify an escaped object key")
        else:
            continue
        if (_credential_name_is_sensitive(unicodedata.normalize("NFKC", name))
                and (quoted is None or followed_by_colon(candidate.end()))):
            raise EvidenceError("cannot safely classify an encoded credential key")
    annotations, values, literals = credential_context(data, source_path)
    typescript_source = bool(
        source_path and source_path.suffix.lower() in {".ts", ".tsx"}
    )
    assignment_matches = list(CREDENTIAL_ASSIGNMENT_RE.finditer(data))
    # Python/TypeScript source contexts already classify quoted property keys
    # structurally. Generic support must not reinterpret a proven dict key,
    # ternary string or switch label as a second assignment.
    source_ranges = [(base, base + len(region)) for base, region, _ in source_regions(data, source_path)]
    generic_quoted = re.compile(
        rb"(?P<quote>[\"'])(?P<key>[A-Za-z0-9_.-]+)(?P=quote)[ \t]*:"
    )
    shadow = bytearray(data)
    generic_keys = []
    for quoted_key in generic_quoted.finditer(data):
        if (any(begin <= quoted_key.start() < finish for begin, finish in source_ranges)
                or not _credential_name_is_sensitive(quoted_key.group("key").decode("ascii"))):
            continue
        key_start, key_end = quoted_key.span("key")
        shadow[key_start - 1] = ord(" ")
        shadow[key_end] = ord(" ")
        generic_keys.append((key_start, quoted_key.end()))
    shadow_bytes = bytes(shadow)
    for key_start, value_start in generic_keys:
        quoted_assignment = CREDENTIAL_ASSIGNMENT_RE.match(shadow_bytes, key_start)
        if quoted_assignment is None:
            if not data[value_start:data.find(b"\n", value_start) if b"\n" in data[value_start:] else len(data)].strip():
                raise EvidenceError("cannot safely redact an incomplete quoted credential value")
        else:
            assignment_matches.append(quoted_assignment)
    assignment_matches.sort(key=lambda match: match.start())
    spans: list[tuple[int, int, str]] = []
    spans.extend(
        (begin, finish, "typescript-fragment")
        for begin, finish, kind in literals
        if kind == "typescript-fallback"
    )
    for start, end, secret in values:
        if not secret:
            continue
        replacement_mode = "quoted"
        if typescript_source and b"`" in data[start:end]:
            fallback = next(
                (
                    match
                    for match in assignment_matches
                    if match.start("value") == start
                    and match.end("value") <= end
                ),
                None,
            )
            if fallback is not None:
                if not assignment_value_is_secret(fallback.group("value")):
                    continue
                end = fallback.end("value")
                replacement_mode = "typescript-fragment"
        spans.append((start, end, replacement_mode))
    incomplete_message = (
        "cannot safely redact an incomplete multiline credential value; "
        "supply complete source in its declared language"
    )
    if any(
        kind == "typescript-unclosed"
        and data[begin:begin + 1] == b"`"
        and b"${" in data[begin:finish]
        for begin, finish, kind in literals
    ):
        raise EvidenceError(incomplete_message)
    for empty in EMPTY_CREDENTIAL_ASSIGNMENT_RE.finditer(data):
        try:
            name = empty.group("key").decode("ascii")
        except UnicodeDecodeError:
            continue
        inside_literal = any(
            begin <= empty.start("key") < finish
            for begin, finish, _kind in literals
        )
        if (
            not inside_literal
            and _credential_name_is_sensitive(name)
            and _line_has_indented_continuation(data, empty.start("key"), empty.end())
        ):
            raise EvidenceError(incomplete_message)
    for match in assignment_matches:
        if match.start() in annotations or any(secret and start <= match.start() < end for start, end, secret in values):
            continue
        start, end = match.span("value")
        literal = next(
            (
                (begin, finish, kind)
                for begin, finish, kind in literals
                if begin <= start < finish
            ),
            None,
        )
        if literal is not None:
            # Keep enclosing Python strings syntactically valid, including
            # embedded examples and multiline docstrings.
            begin, finish, kind = literal
            if kind == "typescript-unclosed":
                raise EvidenceError(incomplete_message)
            if kind == "python":
                spans.append((begin, finish, "quoted"))
            else:
                if not assignment_value_is_secret(match.group("value")):
                    continue
                spans.append((start, end, "typescript-fragment"))
            continue
        line_end = data.find(b"\n", end)
        line_end = len(data) if line_end < 0 else line_end
        tail = data[end:line_end]
        colon = match.group("prefix").rstrip().endswith(b":")
        typed = colon and re.match(rb"[ \t]*(?:[^#\r\n]*?[ \t])?=(?!=)", tail)
        ambiguous_equals_tail = not colon and bool(tail.strip())
        line_start = data.rfind(b"\n", 0, match.start()) + 1
        line_prefix = data[line_start:match.start()]
        structural_key = not line_prefix.strip()
        stripped_prefix = line_prefix.lstrip()
        comment_prefixed = stripped_prefix.startswith(
            (b"#", b"//", b"/*", b"*", b"--", b";")
        )
        block_scalar = (
            colon
            and structural_key
            and YAML_BLOCK_SCALAR_RE.fullmatch(match.group("value").strip()) is not None
        )
        indented_continuation = _line_has_indented_continuation(
            data, match.start(), line_end
        )
        if (
            block_scalar
            or indented_continuation
            or (
                not comment_prefixed
                and _physical_value_needs_continuation(
                    data[start:line_end].rstrip(b"\r")
                )
            )
        ):
            raise EvidenceError(incomplete_message)
        if (
            not typed
            and not ambiguous_equals_tail
            and not assignment_value_is_secret(match.group("value"))
        ):
            continue
        if colon or comment_prefixed or ambiguous_equals_tail:
            # Unknown colon syntax may be YAML, an incomplete diff, or a typed
            # initializer. Comments and an unknown equals assignment with a
            # delimiter suffix have the same uncertain value boundary. Never
            # erase just the first token and expose the remainder.
            comment_close = (
                data.find(b"*/", start, line_end)
                if stripped_prefix.startswith((b"/*", b"*"))
                else -1
            )
            if comment_close >= 0:
                end = comment_close
                while end > start and data[end - 1:end] in {b" ", b"\t"}:
                    end -= 1
            else:
                end = line_end - (
                    1 if data[max(start, line_end - 1):line_end] == b"\r" else 0
                )
        spans.append((start, end, "plain"))
    merged: list[tuple[int, int, str]] = []
    for start, end, replacement_mode in sorted(spans):
        if merged and start < merged[-1][1]:
            previous_start, previous_end, previous_mode = merged.pop()
            if "plain" in {previous_mode, replacement_mode}:
                merged_mode = "plain"
            elif previous_mode == replacement_mode == "quoted":
                merged_mode = "quoted"
            else:
                merged_mode = "typescript-fragment"
            merged.append((previous_start, max(end, previous_end), merged_mode))
        else:
            merged.append((start, end, replacement_mode))
    return merged


def secret_findings(data: bytes, source_path: PurePosixPath | None = None) -> list[str]:
    findings: list[str] = []
    if PRIVATE_KEY_HEADER_RE.search(data):
        findings.append("private-key")
    for label, pattern in HIGH_CONFIDENCE_SECRET_PATTERNS:
        if pattern.search(data):
            findings.append(label)
    if credential_spans(data, source_path):
        findings.append("credential-assignment")
    return findings


def redacted_value(raw_value: bytes, kind: str) -> bytes:
    marker = f"<REDACTED:{kind}>".encode("ascii")
    value = raw_value.strip()
    if (
        len(value) >= 2
        and value[:1] == value[-1:]
        and value[:1] in {b'"', b"'", b"`"}
    ):
        newlines = b"".join(re.findall(rb"\r?\n", value))
        return value[:1] + marker + newlines + value[-1:]
    return marker


def redaction_range(data: bytes, start: int, end: int, kind: str) -> dict[str, object]:
    first = data.count(b"\n", 0, start) + 1
    last = data.count(b"\n", 0, max(start, end - 1)) + 1
    return {"kind": kind, "source_lines": [first, last], "evidence_lines": [first, last]}


def redact_sensitive_lines(data: bytes, counts: Counter[str], ranges: list[dict[str, object]]) -> bytes:
    output: list[bytes] = []
    offset = 0
    for line in data.splitlines(keepends=True):
        start = offset
        offset += len(line)
        stripped = line.strip()
        if not stripped or stripped.startswith((b"#", b";")):
            output.append(line)
            continue
        match = SENSITIVE_LINE_RE.fullmatch(line)
        if match:
            output.append(
                match.group("prefix")
                + redacted_value(match.group("value"), "sensitive-value")
                + match.group("suffix")
            )
        else:
            newline = b"\r\n" if line.endswith(b"\r\n") else b"\n" if line.endswith(b"\n") else b""
            output.append(b"<REDACTED:sensitive-line>" + newline)
        counts["sensitive-value"] += 1
        ranges.append(redaction_range(data, start, offset, "sensitive-value"))
    return b"".join(output)


def redact_data(
    data: bytes, path_reason: str | None, *, source_path: PurePosixPath | None = None,
    ranges: list[dict[str, object]] | None = None,
) -> tuple[bytes, dict[str, int]]:
    counts: Counter[str] = Counter()
    ranges = ranges if ranges is not None else []
    if PRIVATE_KEY_HEADER_RE.search(data):
        counts["private-key-file"] += 1
        location = redaction_range(data, 0, len(data), "private-key-file")
        location["evidence_lines"] = [1, 1]
        ranges.append(location)
        data = b"<REDACTED:private-key-file>\n"
    elif path_reason in {"credential-filename", "credential-extension"}:
        data = redact_sensitive_lines(data, counts, ranges)
    elif path_reason == "environment-file":
        data = redact_sensitive_lines(data, counts, ranges)

    for label, pattern in HIGH_CONFIDENCE_SECRET_PATTERNS:
        marker = f"<REDACTED:{label}>".encode("ascii")
        ranges.extend(redaction_range(data, match.start(), match.end(), label) for match in pattern.finditer(data))
        data, count = pattern.subn(marker, data)
        if count:
            counts[label] += count

    replacements = credential_spans(data, source_path)
    for start, end, replacement_mode in reversed(replacements):
        raw = data[start:end]
        if replacement_mode == "plain" and re.search(
            rb"(?<![=])=(?!=)[ \t]*(?:$|#|[([{]|\"\"\"|''')|\\[ \t]*$",
            raw,
        ):
            raise EvidenceError(
                "cannot safely redact an incomplete multiline credential value; "
                "supply complete source in its declared language"
            )
        counts["credential-assignment"] += 1
        ranges.append(redaction_range(data, start, end, "credential-assignment"))
        if replacement_mode == "quoted":
            newlines = b"".join(re.findall(rb"\r?\n", raw))
            quote = b'"""' if newlines else b'"'
            replacement = quote + b"<REDACTED:credential-assignment>" + newlines + quote
        elif replacement_mode == "typescript-fragment":
            stripped = raw.strip()
            if (
                len(stripped) >= 2
                and stripped[:1] == stripped[-1:]
                and stripped[:1] in {b'"', b"'"}
            ):
                replacement = stripped[:1] + b"REDACTED" + stripped[-1:]
            else:
                replacement = b"REDACTED"
        else:
            replacement = redacted_value(raw, "credential-assignment")
            if data[end:end + 2] == b"*/":
                replacement += b" "
        data = data[:start] + replacement + data[end:]
    residual = secret_findings(data, source_path)
    if residual:
        raise EvidenceError(
            "redaction coverage failed; residual credential pattern: "
            + ", ".join(sorted(set(residual)))
        )
    return data, dict(sorted(counts.items()))


def scan_prompt_bytes(data: bytes, source_path: PurePosixPath | None = None) -> None:
    if b"\0" in data:
        raise EvidenceError("prompt must be UTF-8 text without NUL bytes")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvidenceError("prompt must be valid UTF-8 text") from exc
    findings = secret_findings(data, source_path)
    if findings:
        raise EvidenceError(
            "prompt contains a high-confidence credential pattern ("
            + ", ".join(sorted(set(findings)))
            + "); redact it"
        )


_FORM_COMPONENT = rb"(?:%[0-9A-Fa-f]{2}|[A-Za-z0-9._~+*-])*"


_FORM_KEY = rb"(?:%[0-9A-Fa-f]{2}|[A-Za-z0-9_.+-])+"


_FORM_PAIR = _FORM_KEY + b"=" + _FORM_COMPONENT


_FORM_LITERAL_RE = re.compile(
    rb"(?P<quote>['\"])(?P<form>" + _FORM_PAIR + rb"(?:&" + _FORM_PAIR + rb")*)(?P=quote)"
)


_FORM_CREDENTIAL_HINT_RE = re.compile(
    rb"[\"'&?][ \t]*(?P<name>" + _FORM_KEY + rb")[ \t]*="
)


_UNQUOTED_ENCODED_FORM_KEY_RE = re.compile(
    rb"(?<![A-Za-z0-9_.%])(?P<name>(?:%[0-9A-Fa-f]{2}|[A-Za-z0-9_.-])"
    rb"(?:%[0-9A-Fa-f]{2}|[A-Za-z0-9_.+-])*)[ \t]*="
)


def _form_name_is_sensitive(name: bytes, *, diff_line: int) -> bool:
    from urllib.parse import unquote_to_bytes

    try:
        decoded = unquote_to_bytes(name.replace(b"+", b" ")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvidenceError(
            f"Git diff refused: reason=invalid-form-key-encoding; diff_line={diff_line}; "
            "form field name is not valid UTF-8"
        ) from exc
    return _credential_name_is_sensitive(unicodedata.normalize("NFKC", decoded))


def redact_git_diff_urlencoded_forms(diff: bytes) -> bytes:
    """Hide complete form literals with credential fields in Git hunk lines.

    An unclosed or malformed literal is left intact for the ordinary prompt
    scanner to reject. Replacing the complete literal avoids treating `&` as a
    proven boundary in unrelated source syntax.
    """
    from urllib.parse import unquote_to_bytes

    output: list[bytes] = []
    sensitive_values: set[bytes] = set()
    in_hunk = False
    for line_number, line in enumerate(diff.splitlines(keepends=True), 1):
        if line.startswith(b"diff --git "):
            in_hunk = False
        elif line.startswith(b"@@ "):
            in_hunk = True
        if in_hunk and line[:1] in {b"+", b"-", b" "}:
            def replace(match: re.Match[bytes]) -> bytes:
                fields = match.group("form").split(b"&")
                sensitive = False
                for field in fields:
                    name, value = field.split(b"=", 1)
                    if _form_name_is_sensitive(name, diff_line=line_number):
                        sensitive = True
                        if b"%" in value:
                            raise EvidenceError(
                                "Git diff refused: reason=encoded-credential-value; "
                                f"diff_line={line_number}; "
                                "percent-encoded credential aliases are not yet supported"
                            )
                        if value:
                            sensitive_values.add(value)
                            sensitive_values.add(unquote_to_bytes(value.replace(b"+", b" ")))
                if not sensitive:
                    return match.group(0)
                quote = match.group("quote")
                return quote + b"<REDACTED:urlencoded-form>" + quote

            replaced = _FORM_LITERAL_RE.sub(replace, line)
            if any(
                _form_name_is_sensitive(match.group("name"), diff_line=line_number)
                for match in _FORM_CREDENTIAL_HINT_RE.finditer(replaced)
            ):
                raise EvidenceError(
                    "Git diff refused: reason=unbounded-form-literal; "
                    f"diff_line={line_number}; "
                    "a complete URL-encoded credential literal is required"
                )
            line = replaced
        output.append(line)
    visible = b"".join(output)
    for value in sorted(sensitive_values, key=len, reverse=True):
        if not value or value == b"REDACTED":
            continue
        if len(value) < 8 and value in visible:
            raise EvidenceError("short URL-encoded credential value repeats outside its form")
        if len(value) >= 8:
            visible = visible.replace(value, b"REDACTED")
    return visible


def redact_git_diff(diff: bytes) -> bytes:
    """Scan and redact a complete Git diff while preserving its line structure."""
    in_hunk = False
    for line_number, line in enumerate(diff.splitlines(), 1):
        if line.startswith(b"diff --git "):
            in_hunk = False
        elif line.startswith(b"@@ "):
            in_hunk = True
        if not in_hunk or line[:1] not in {b"+", b"-", b" "}:
            continue
        incomplete = re.search(
            rb"(?i)\b(?P<key>[A-Za-z0-9_.-]+)[ \t]*(?:[\"'?!][ \t]*)?[:=][ \t]*(?:(?://|/\*|#)[^\r\n]*)?\r?$",
            line,
        )
        if incomplete and _credential_name_is_sensitive(
            incomplete.group("key").decode("ascii")
        ):
            raise EvidenceError(
                "Git diff refused: reason=incomplete-credential-value; "
                f"diff_line={line_number}; "
                "a complete source value is required before redaction"
            )
    form_redacted = redact_git_diff_urlencoded_forms(diff)
    visible, _counts = redact_data(form_redacted, None)
    original_lines = diff.splitlines(keepends=True)
    visible_lines = visible.splitlines(keepends=True)
    if len(original_lines) != len(visible_lines):
        raise EvidenceError("redacted Git diff changed its line count")
    in_hunk = False
    for original, replacement in zip(original_lines, visible_lines):
        if original.startswith(b"diff --git "):
            in_hunk = False
        elif original.startswith(b"@@ "):
            in_hunk = True
        if in_hunk and original[:1] in {b"+", b"-", b" "}:
            if replacement[:1] != original[:1]:
                raise EvidenceError("redacted Git diff changed a hunk line prefix")
        elif replacement != original:
            raise EvidenceError("redacted Git diff changed its metadata")
    scan_prompt_bytes(visible)
    return visible


def sanitize_git_diff(diff: bytes) -> SanitizedEvidence:
    """Prepare a review representation; ambiguous content becomes opaque bytes.

    The strict scanner stays independently callable. Only its content decision
    is transformed here, never a host, source-read or target-integrity refusal.
    """
    def bounded_redaction(data: bytes) -> bytes:
        if any(
            line == b"GIT binary patch" or line.startswith(b"Binary files ")
            for line in data.splitlines()
        ):
            raise EvidenceError("binary Git evidence has no safe textual representation")
        visible = redact_git_diff(data)
        # The URL-encoded form pass knows each complete value and checks its
        # aliases across the whole diff. Generic assignment masking does not
        # prove aliases absent from paths, metadata or unrelated lines.
        if visible != redact_git_diff_urlencoded_forms(data):
            raise EvidenceError("unbounded credential aliases require opaque Git evidence")
        return visible

    return sanitize(
        diff, redact=bounded_redaction, verify=scan_prompt_bytes,
        content_errors=(EvidenceError, RecursionError),
    )


def sanitize_text(data: bytes, source_path: PurePosixPath | None = None) -> SanitizedEvidence:
    """Sanitize completely acquired pre-freeze context, not a frozen packet."""
    if source_path is not None and secret_path_reason(source_path) is not None:
        from evidence_sanitizer import withhold
        return withhold(data, reason="bundle-withheld")
    return sanitize(
        data, redact=lambda value: redact_data(value, None, source_path=source_path)[0],
        verify=lambda value: scan_prompt_bytes(value, source_path), content_errors=(EvidenceError, RecursionError),
    )


def validate_review_output_bytes(data: bytes) -> None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvidenceError("review output must be valid UTF-8 text") from exc
    if not text.strip():
        raise EvidenceError("review output must contain non-whitespace text")
    if any(
        (unicodedata.category(character) == "Cc" and character not in "\n\r\t")
        or (character == "\r" and (index + 1 == len(text) or text[index + 1] != "\n"))
        for index, character in enumerate(text)
    ):
        raise EvidenceError("review output contains forbidden control characters")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("sanitize-git-diff", "sanitize-text", "redact-git-diff", "scan-prompt"))
    parser.add_argument('--source-path', help='Literal relative path of an already acquired Git blob; never read from disk.')
    args = parser.parse_args()
    try:
        source_path = None
        if args.source_path is not None:
            source_path = PurePosixPath(args.source_path)
            if (args.operation != 'sanitize-text' or source_path.is_absolute() or not source_path.name
                    or '..' in source_path.parts or source_path.as_posix() != args.source_path
                    or any(ord(c) < 32 for c in args.source_path)):
                raise EvidenceError('invalid source-path metadata')
        if args.operation in ("sanitize-git-diff", "sanitize-text"):
            transform = (sanitize_git_diff if args.operation == "sanitize-git-diff" else
                         lambda value: sanitize_text(value, source_path))
            sys.stdout.buffer.write(sanitize_stream(sys.stdin.buffer, transform=transform).wire_bytes())
        else:
            data = sys.stdin.buffer.read(DEFAULT_MAX_PROMPT_BYTES + 1)
            if len(data) > DEFAULT_MAX_PROMPT_BYTES:
                raise EvidenceError("packet exceeds the size limit")
            if args.operation == "redact-git-diff":
                sys.stdout.buffer.write(redact_git_diff(data))
            else:
                scan_prompt_bytes(data)
        return 0
    except (EvidenceError, OSError, ValueError):
        print("error: evidence processing failed", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
