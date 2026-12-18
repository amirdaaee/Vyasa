from vyasa.processor.digest.outline import outline_source

PYTHON = '''import os
from billing.core import Invoice

class Ledger(Base):
    """Keeps running totals."""

    def post(self, amount: int) -> None:
        """Post an entry."""
        self.total += amount
        audit_log.write("posted")

def build_report(rows):
    summary = compute_summary(rows)
    return render(summary)
'''

TYPESCRIPT = """import { db } from "./db";
/** Greets a user. */
export function greet(name: string): string {
  return console.log("hi " + name);
}
export class Service extends Base {
  run(x: number): void { cache.set(x); }
}
"""

GO = """package billing

import "fmt"

// Invoice holds a bill.
type Invoice struct {
	Total int
}

// Render prints the invoice.
func (i *Invoice) Render(w Writer) error {
	fmt.Fprintf(w, "total %d", i.Total)
	return nil
}
"""


def test_python_outline_has_signatures_not_bodies() -> None:
    text = outline_source(PYTHON, "python")
    assert text is not None
    assert "class Ledger(Base):" in text
    assert "def post(self, amount: int) -> None:" in text
    assert "def build_report(rows):" in text
    assert "Keeps running totals." in text
    assert "import os" in text
    assert "audit_log.write" not in text
    assert "compute_summary" not in text


def test_typescript_outline_has_signatures_not_bodies() -> None:
    text = outline_source(TYPESCRIPT, "typescript")
    assert text is not None
    assert "function greet(name: string): string { ... }" in text
    assert "class Service extends Base {" in text
    assert "run(x: number): void { ... }" in text
    assert "Greets a user." in text
    assert "console.log" not in text
    assert "cache.set" not in text


def test_go_outline_has_signatures_not_bodies() -> None:
    text = outline_source(GO, "go")
    assert text is not None
    assert "type Invoice struct { ... }" in text
    assert "func (i *Invoice) Render(w Writer) error { ... }" in text
    assert "Render prints the invoice." in text
    assert "fmt.Fprintf" not in text


def test_outline_returns_none_when_nothing_useful() -> None:
    assert outline_source("x = 1\n", "python") is None
    assert outline_source("", "python") is None


def test_outline_never_raises_on_broken_input() -> None:
    result = outline_source("def (((:\n  %%%", "python")
    assert result is None or isinstance(result, str)
    assert outline_source("\x00\x01 garbage", "no-such-language") is None
