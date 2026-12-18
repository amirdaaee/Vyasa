import re
from pathlib import PurePosixPath

TIER_ORDER = ("doc", "manifest", "deploy", "contract", "entry", "source", "test", "other")

_EXT_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "c_sharp",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".scala": "scala",
    ".swift": "swift",
    ".ex": "elixir",
    ".exs": "elixir",
    ".lua": "lua",
    ".sh": "bash",
    ".bash": "bash",
}

_DOC_EXT = {".md", ".rst", ".adoc", ".txt", ""}
_DOC_STEMS = {"readme", "architecture", "contributing", "changelog", "changes", "history", "design"}
_DOC_DIRS = {"docs", "doc", "documentation", "adr", "adrs", "decisions"}

_DEPLOY_NAMES = {
    "makefile",
    "gnumakefile",
    "justfile",
    ".justfile",
    "procfile",
    "tiltfile",
    "jenkinsfile",
    ".gitlab-ci.yml",
    ".gitlab-ci.yaml",
    ".drone.yml",
    "skaffold.yaml",
    "chart.yaml",
    "compose.yaml",
    "compose.yml",
}
_DEPLOY_DIRS = {
    "k8s",
    "kubernetes",
    "helm",
    "charts",
    "manifests",
    "deploy",
    "deployment",
    "deployments",
    "infra",
    "terraform",
    "ops",
}
_DEPLOY_DIR_EXT = {".yaml", ".yml", ".tf", ".hcl", ".tfvars", ".tpl"}

_MANIFEST_NAMES = {
    "package.json",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "pipfile",
    "go.mod",
    "cargo.toml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
    "composer.json",
    "gemfile",
    "mix.exs",
    "build.sbt",
    "deno.json",
    "deno.jsonc",
    "pubspec.yaml",
    "cmakelists.txt",
    "package.swift",
    "environment.yml",
    "environment.yaml",
}
_MANIFEST_EXT = {".csproj", ".fsproj", ".vbproj", ".gemspec"}

_CONTRACT_EXT = {".proto", ".graphql", ".gql", ".avsc", ".thrift", ".wsdl", ".xsd", ".fbs"}
_CONFIG_EXT = {".yaml", ".yml", ".json", ".toml", ".ini", ".env", ".conf", ".properties", ".cfg"}
_SAMPLE_MARKERS = {"example", "sample", "template", "dist"}

_ENTRY_STEMS = {
    "main",
    "app",
    "server",
    "index",
    "__main__",
    "manage",
    "wsgi",
    "asgi",
    "program",
    "startup",
    "bootstrap",
    "application",
    "routes",
    "routing",
    "urls",
    "router",
    "routers",
}

_TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "testing", "testdata"}
_TEST_NAME_RE = re.compile(
    r"^test_|_test\.|_spec\.|\.test\.|\.spec\.|tests?\.(java|kt|cs|php|scala)$|^conftest\.py$"
)
_GENERATED_NAME_RE = re.compile(
    r"(\.pb\.(go|h|cc)|_pb2(_grpc)?\.py|\.generated\.|\.g\.dart|\.designer\.cs)$"
)


def _parts(path: str) -> tuple[list[str], str, str]:
    pure = PurePosixPath(path)
    dirs = [p.lower() for p in pure.parent.parts if p not in ("", ".")]
    name = pure.name.lower()
    return dirs, name, pure.suffix.lower()


def detect_language(path: str) -> str | None:
    _, _, ext = _parts(path)
    return _EXT_LANG.get(ext)


def is_test_path(path: str) -> bool:
    dirs, name, _ = _parts(path)
    if detect_language(path) is None:
        return False
    return any(d in _TEST_DIRS for d in dirs) or bool(_TEST_NAME_RE.search(name))


def is_generated_name(path: str) -> bool:
    return bool(_GENERATED_NAME_RE.search(path.lower()))


def is_migration(path: str) -> bool:
    dirs, _, ext = _parts(path)
    return ext == ".sql" and any(d in ("migrations", "migrate") for d in dirs)


def _is_doc(dirs: list[str], name: str, ext: str) -> bool:
    stem = name.split(".", 1)[0]
    if stem in _DOC_STEMS and ext in _DOC_EXT:
        return True
    return bool(dirs) and dirs[0] in _DOC_DIRS and ext in _DOC_EXT - {""}


def _is_deploy(dirs: list[str], name: str, ext: str, path: str) -> bool:
    if name in _DEPLOY_NAMES or name.startswith("dockerfile") or name == "containerfile":
        return True
    if ext in (".dockerfile", ".tf", ".tfvars", ".hcl"):
        return True
    if name.startswith(("docker-compose", "compose.")) and ext in (".yaml", ".yml"):
        return True
    if path.lower().startswith((".github/workflows/", ".circleci/")) and ext in (".yaml", ".yml"):
        return True
    if name.startswith("values") and ext in (".yaml", ".yml"):
        return True
    return bool(_DEPLOY_DIRS.intersection(dirs)) and ext in _DEPLOY_DIR_EXT


def _is_manifest(name: str, ext: str) -> bool:
    if name in _MANIFEST_NAMES or ext in _MANIFEST_EXT:
        return True
    return name.startswith("requirements") and ext in (".txt", ".in")


def _is_contract(name: str, ext: str) -> bool:
    if ext in _CONTRACT_EXT:
        return True
    if (name.startswith(("openapi", "swagger"))) and ext in (".yaml", ".yml", ".json"):
        return True
    if ext == ".sql":
        return True
    parts = name.split(".")
    if any(p in _SAMPLE_MARKERS for p in parts[1:]):
        return name.startswith(".env") or ext in _CONFIG_EXT or name.startswith("env.")
    return False


def classify(path: str) -> str:
    dirs, name, ext = _parts(path)
    if is_test_path(path):
        return "test"
    if _is_doc(dirs, name, ext):
        return "doc"
    if _is_deploy(dirs, name, ext, path):
        return "deploy"
    if _is_manifest(name, ext):
        return "manifest"
    if _is_contract(name, ext):
        return "contract"
    if detect_language(path) is not None and name.split(".", 1)[0] in _ENTRY_STEMS:
        return "entry"
    if detect_language(path) is not None:
        return "source"
    return "other"
