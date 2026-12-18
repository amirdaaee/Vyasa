from vyasa.processor.digest.tree import render_tree


def test_renders_nested_structure_deterministically() -> None:
    paths = ["src/a/x.py", "src/b.py", "README.md"]
    first = render_tree(paths, max_depth=6, max_entries_per_dir=30)
    assert first == render_tree(list(reversed(paths)), max_depth=6, max_entries_per_dir=30)
    assert "src/" in first
    assert "x.py" in first
    assert first.index("src/") < first.index("README.md")


def test_collapses_directories_beyond_depth() -> None:
    paths = ["a/b/c/d/deep.py", "a/b/c/d/more.ts"]
    text = render_tree(paths, max_depth=2, max_entries_per_dir=30)
    assert "c/ (2 files: 1 .py, 1 .ts)" in text
    assert "deep.py" not in text


def test_collapses_overflow_entries() -> None:
    paths = [f"components/c{i}.tsx" for i in range(40)] + [f"components/c{i}.ts" for i in range(3)]
    text = render_tree(paths, max_depth=6, max_entries_per_dir=10)
    assert "more (" in text
    assert text.count(".tsx") < 40


def test_empty_paths() -> None:
    assert render_tree([], max_depth=3, max_entries_per_dir=10) == "(empty)"
