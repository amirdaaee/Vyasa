import re

import tree_sitter_language_pack as pack
from tree_sitter import Node, Parser

from vyasa.log import get_logger

MAX_OUTLINE_LINES = 300
MAX_IMPORT_LINES = 6
MAX_HEADER_CHARS = 200
INDENT = "    "

log = get_logger(__name__)

_IMPORT_TYPES = {
    "import_statement",
    "import_from_statement",
    "future_import_statement",
    "import_declaration",
    "use_declaration",
    "preproc_include",
    "using_directive",
    "namespace_use_declaration",
    "import_header",
}
_COMMON_FUNC = {"function_declaration", "function_definition", "method_definition"}
_COMMON_CONTAINER = {
    "class_declaration",
    "interface_declaration",
    "module",
    "namespace_declaration",
    "trait_declaration",
}
_WRAP_TYPES = {"export_statement", "decorated_definition"}
_BODY_TYPES = {
    "block",
    "compound_statement",
    "statement_block",
    "class_body",
    "declaration_list",
    "field_declaration_list",
    "interface_body",
    "enum_body",
    "body_statement",
    "function_body",
    "object_body",
    "method_body",
}

_FUNC_TYPES: dict[str, set[str]] = {
    "python": {"function_definition"},
    "javascript": _COMMON_FUNC | {"generator_function_declaration"},
    "typescript": _COMMON_FUNC | {"method_signature", "function_signature"},
    "tsx": _COMMON_FUNC | {"method_signature", "function_signature"},
    "go": {"function_declaration", "method_declaration"},
    "java": {"method_declaration", "constructor_declaration"},
    "rust": {"function_item", "function_signature_item"},
    "ruby": {"method", "singleton_method"},
    "php": {"function_definition", "method_declaration"},
    "c_sharp": {"method_declaration", "constructor_declaration", "local_function_statement"},
    "kotlin": {"function_declaration"},
    "scala": {"function_definition"},
    "swift": {"function_declaration", "init_declaration"},
    "c": {"function_definition"},
    "cpp": {"function_definition"},
}
_CONTAINER_TYPES: dict[str, set[str]] = {
    "python": {"class_definition"},
    "javascript": _COMMON_CONTAINER | {"class", "class_declaration"},
    "typescript": _COMMON_CONTAINER | {"abstract_class_declaration", "internal_module"},
    "tsx": _COMMON_CONTAINER | {"abstract_class_declaration", "internal_module"},
    "go": set(),
    "java": {"class_declaration", "interface_declaration", "record_declaration"},
    "rust": {"impl_item", "trait_item", "mod_item"},
    "ruby": {"class", "module"},
    "php": {"class_declaration", "interface_declaration", "trait_declaration"},
    "c_sharp": {
        "class_declaration",
        "struct_declaration",
        "interface_declaration",
        "record_declaration",
        "namespace_declaration",
    },
    "kotlin": {"class_declaration", "object_declaration"},
    "scala": {"class_definition", "object_definition", "trait_definition"},
    "swift": {"class_declaration", "protocol_declaration"},
}
_LEAF_TYPES: dict[str, set[str]] = {
    "typescript": {"type_alias_declaration", "enum_declaration"},
    "tsx": {"type_alias_declaration", "enum_declaration"},
    "javascript": {"enum_declaration"},
    "go": {"type_declaration"},
    "java": {"enum_declaration"},
    "rust": {"struct_item", "enum_item", "union_item", "type_item"},
    "c_sharp": {"enum_declaration"},
    "php": {"enum_declaration"},
    "kotlin": set(),
}
_BRACE_LANGS = {
    "javascript",
    "typescript",
    "tsx",
    "go",
    "java",
    "rust",
    "php",
    "c_sharp",
    "kotlin",
    "scala",
    "swift",
    "c",
    "cpp",
}
_END_LANGS = {"ruby": "end"}
_COMMENT_PREFIX = {"ruby": "#", "bash": "#", "lua": "--", "elixir": "#"}

_REGEX_KEYWORDS = re.compile(
    r"^\s*(?:export\s+|pub\s+|public\s+|private\s+|protected\s+|internal\s+|static\s+"
    r"|abstract\s+|final\s+|async\s+|override\s+|sealed\s+|open\s+|data\s+)*"
    r"(?:def|func|fn|function|class|struct|interface|enum|trait|module|object|impl"
    r"|protocol|record|type|namespace)\b"
)


def _text(src: bytes, node: Node) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _one_line(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > MAX_HEADER_CHARS:
        collapsed = collapsed[: MAX_HEADER_CHARS - 3] + "..."
    return collapsed


def _body(node: Node) -> Node | None:
    body = node.child_by_field_name("body")
    if body is not None:
        return body
    for child in node.named_children:
        if child.type in _BODY_TYPES:
            return child
    return None


def _strip_comment(raw: str) -> str:
    for line in raw.splitlines():
        cleaned = re.sub(r"^\s*(/\*\*|/\*|\*/|\*|///|//!|//|#|--)", "", line).strip(" */\t")
        if cleaned and not cleaned.startswith("@"):
            return cleaned
    return ""


def _leading_doc(src: bytes, node: Node) -> str:
    candidate = node
    if node.parent is not None and node.parent.type in _WRAP_TYPES:
        candidate = node.parent
    prev = candidate.prev_named_sibling
    if prev is not None and "comment" in prev.type:
        return _strip_comment(_text(src, prev))
    return ""


def _python_docstring(src: bytes, body: Node | None) -> str:
    if body is None or not body.named_children:
        return ""
    first = body.named_children[0]
    if first.type == "docstring":
        string = first
    elif first.type == "expression_statement" and first.named_children:
        string = first.named_children[0]
    else:
        return ""
    if string.type not in ("string", "docstring"):
        return ""
    raw = _text(src, string).strip("\"' \t")
    for line in raw.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _signature(src: bytes, node: Node, body: Node | None) -> str:
    end = body.start_byte if body is not None else node.end_byte
    head = src[node.start_byte : end].decode("utf-8", errors="replace")
    if body is None and "{" in head:
        head = head[: head.index("{")]
    return _one_line(head)


class _Outliner:
    def __init__(self, src: bytes, language: str) -> None:
        self.src = src
        self.language = language
        self.lines: list[str] = []
        self.func_types = _FUNC_TYPES.get(language, set())
        self.container_types = _CONTAINER_TYPES.get(language, set())
        self.leaf_types = _LEAF_TYPES.get(language, set())
        self.brace = language in _BRACE_LANGS
        self.end_word = _END_LANGS.get(language)
        self.comment = _COMMENT_PREFIX.get(language, "//")

    def _emit_doc(self, node: Node, indent: str) -> None:
        if self.language == "python":
            return
        doc = _leading_doc(self.src, node)
        if doc:
            self.lines.append(f"{indent}{self.comment} {doc}")

    def _tail(self, indent: str) -> str:
        if self.brace:
            return f"{indent}}}"
        return f"{indent}{self.end_word}" if self.end_word else ""

    def visit(self, node: Node, depth: int) -> None:
        if len(self.lines) >= MAX_OUTLINE_LINES:
            return
        indent = INDENT * depth
        kind = node.type
        if kind in _WRAP_TYPES:
            for child in node.named_children:
                self.visit(child, depth)
            return
        if kind in self.leaf_types:
            self._leaf(node, indent)
        elif kind in self.func_types:
            self._function(node, depth)
        elif kind in self.container_types:
            self._container(node, depth)
        elif kind in ("lexical_declaration", "variable_declaration") and self.language in (
            "javascript",
            "typescript",
            "tsx",
        ):
            self._arrow(node, depth)

    def _leaf(self, node: Node, indent: str) -> None:
        body = _body(node)
        head = _signature(self.src, node, body)
        self._emit_doc(node, indent)
        has_braces = body is not None or "{" in _text(self.src, node)
        if has_braces and self.brace:
            self.lines.append(f"{indent}{head.rstrip(' {')} {{ ... }}")
        else:
            self.lines.append(f"{indent}{head}")

    def _function(self, node: Node, depth: int) -> None:
        indent = INDENT * depth
        body = _body(node)
        head = _signature(self.src, node, body)
        if self.language == "python":
            self._emit_doc(node, indent)
            self.lines.append(f"{indent}{head.rstrip(':')}:")
            doc = _python_docstring(self.src, body)
            if doc:
                self.lines.append(f'{indent}{INDENT}"""{doc}"""')
            self.lines.append(f"{indent}{INDENT}...")
            return
        self._emit_doc(node, indent)
        if self.brace:
            suffix = " { ... }" if body is not None else ""
            self.lines.append(f"{indent}{head.rstrip(' {')}{suffix}")
        else:
            self.lines.append(f"{indent}{head}")
            self.lines.append(f"{indent}{INDENT}...")
            if self.end_word:
                self.lines.append(f"{indent}{self.end_word}")

    def _container(self, node: Node, depth: int) -> None:
        indent = INDENT * depth
        body = _body(node)
        head = _signature(self.src, node, body)
        self._emit_doc(node, indent)
        if self.language == "python":
            self.lines.append(f"{indent}{head.rstrip(':')}:")
            doc = _python_docstring(self.src, body)
            if doc:
                self.lines.append(f'{indent}{INDENT}"""{doc}"""')
            before = len(self.lines)
            for child in body.named_children if body is not None else []:
                self.visit(child, depth + 1)
            if len(self.lines) == before:
                self.lines.append(f"{indent}{INDENT}...")
            return
        if self.brace:
            self.lines.append(f"{indent}{head.rstrip(' {')} {{")
        else:
            self.lines.append(f"{indent}{head}")
        before = len(self.lines)
        for child in body.named_children if body is not None else []:
            self.visit(child, depth + 1)
        if len(self.lines) == before:
            self.lines.append(f"{indent}{INDENT}...")
        tail = self._tail(indent)
        if tail:
            self.lines.append(tail)

    def _arrow(self, node: Node, depth: int) -> None:
        indent = INDENT * depth
        keyword = _text(self.src, node).split(None, 1)[0]
        for declarator in node.named_children:
            if declarator.type != "variable_declarator":
                continue
            value = declarator.child_by_field_name("value")
            name = declarator.child_by_field_name("name")
            if value is None or name is None:
                continue
            if value.type not in ("arrow_function", "function_expression", "function"):
                continue
            params = value.child_by_field_name("parameters")
            params_text = _one_line(_text(self.src, params)) if params is not None else "()"
            self._emit_doc(node, indent)
            arrow = " =>" if value.type == "arrow_function" else ""
            self.lines.append(
                f"{indent}{keyword} {_text(self.src, name)} = {params_text}{arrow} {{ ... }}"
            )


def _imports(src: bytes, root: Node) -> list[str]:
    found = [_one_line(_text(src, c)) for c in root.named_children if c.type in _IMPORT_TYPES]
    if not found:
        return []
    shown = found[:MAX_IMPORT_LINES]
    if len(found) > MAX_IMPORT_LINES:
        shown.append(f"... ({len(found) - MAX_IMPORT_LINES} more imports)")
    return shown


def _tree_outline(text: str, language: str) -> str | None:
    src = text.encode("utf-8")
    parser = Parser(pack.get_language(language))
    root = parser.parse(src).root_node
    outliner = _Outliner(src, language)
    for child in root.named_children:
        outliner.visit(child, 0)
    imports = _imports(src, root)
    body = [*imports, *outliner.lines[:MAX_OUTLINE_LINES]]
    if not body:
        return None
    return "\n".join(body)


def _regex_outline(text: str) -> str | None:
    lines: list[str] = []
    for line in text.splitlines():
        if _REGEX_KEYWORDS.match(line):
            lines.append(_one_line(line).rstrip(" {:"))
        if len(lines) >= MAX_OUTLINE_LINES:
            break
    return "\n".join(lines) if lines else None


def outline_source(text: str, language: str) -> str | None:
    try:
        result = _tree_outline(text, language)
    except Exception as exc:
        log.debug("outline_tree_failed", language=language, error=str(exc))
        result = None
    if result is None:
        try:
            result = _regex_outline(text)
        except Exception as exc:
            log.debug("outline_regex_failed", language=language, error=str(exc))
            return None
    return result or None
