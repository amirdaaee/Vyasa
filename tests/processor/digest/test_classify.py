import pytest

from vyasa.processor.digest.classify import classify, detect_language, is_test_path


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("README.md", "doc"),
        ("docs/architecture/overview.md", "doc"),
        ("docs/adr/0001-use-kafka.md", "doc"),
        ("package.json", "manifest"),
        ("services/api/pyproject.toml", "manifest"),
        ("requirements-dev.txt", "manifest"),
        ("Dockerfile", "deploy"),
        ("docker-compose.yml", "deploy"),
        (".gitlab-ci.yml", "deploy"),
        (".github/workflows/ci.yml", "deploy"),
        ("Makefile", "deploy"),
        ("infra/main.tf", "deploy"),
        ("openapi.yaml", "contract"),
        ("schema/api.proto", "contract"),
        (".env.example", "contract"),
        ("config.example.yaml", "contract"),
        ("db/migrations/0001_init.sql", "contract"),
        ("cmd/server/main.go", "entry"),
        ("src/app.py", "entry"),
        ("src/billing/invoice.py", "source"),
        ("tests/test_invoice.py", "test"),
        ("web/src/App.test.tsx", "test"),
        ("assets/logo.bin", "other"),
    ],
)
def test_classify_tiers(path: str, tier: str) -> None:
    assert classify(path) == tier


@pytest.mark.parametrize(
    ("path", "language"),
    [
        ("a/b.py", "python"),
        ("web/app.tsx", "tsx"),
        ("web/app.ts", "typescript"),
        ("svc/main.go", "go"),
        ("lib/x.rs", "rust"),
        ("Foo.java", "java"),
        ("Foo.cs", "c_sharp"),
        ("README.md", None),
        ("Dockerfile", None),
    ],
)
def test_detect_language(path: str, language: str | None) -> None:
    assert detect_language(path) == language


def test_test_detection_requires_code() -> None:
    assert is_test_path("spec/billing_spec.rb")
    assert not is_test_path("spec/openapi.yaml")
