import random

from mini_copilot.parsing.cst.repair import CheckpointScanner, ClosingScanner, FreshScanner, closing_suffix


def test_closing_suffix_closes_innermost_first() -> None:
    assert closing_suffix("int main() {\n  x = foo(a[") == b"]);}"


def test_closing_suffix_ignores_brackets_in_strings_and_comments() -> None:
    assert closing_suffix('void f() { s = "(("; /* { */ g(') == b");}"


def test_closing_suffix_finishes_open_string_comment_and_if() -> None:
    assert closing_suffix('#ifndef G\nvoid f() { s = "ab') == b'";}\n#endif'
    assert closing_suffix("int x; // note (") == b"\n"
    assert closing_suffix("int x; /* note (") == b"*/"


TRICKY = rb"""#ifndef G
#define G
#include <vector> // (
namespace n {
/* { [ ( */
template <typename T> int f(T x[3]) {
  auto s = "a(\"{"; char c = '{'; char q = '\'';
  auto r = R"x(raw ) { "( )x";
  int big = 1'000'000;
#if defined(A) && (B)
  return g(x[0], {1, 2});
#else
  return h(s, [](int a) { return a; });
#endif
}
}  // n
#endif
"""


def test_checkpoint_scanner_matches_a_fresh_scan_under_random_edits() -> None:
    rng = random.Random(7)
    scanner = CheckpointScanner(checkpoint_every=16)
    text = b""
    for _ in range(3000):
        action = rng.random()
        if action < 0.6:  # type the next character of the file
            text = TRICKY[: len(text) + 1]
        elif action < 0.75:  # backspace
            text = text[:-1]
        elif action < 0.85:  # move the cursor somewhere earlier
            text = text[: rng.randrange(len(text) + 1)]
        else:  # overwrite a byte in the middle with something tricky
            if text:
                i = rng.randrange(len(text))
                text = text[:i] + rng.choice([b'"', b"'", b"(", b"}", b"/", b"*", b"\n", b"x"]) + text[i + 1 :]
        assert scanner.suffix(text) == closing_suffix(text), text


def test_closing_scanner_is_abstract() -> None:
    import pytest

    with pytest.raises(TypeError):
        ClosingScanner()  # type: ignore[abstract]


def test_fresh_scanner_keeps_no_state_between_calls() -> None:
    scanner = FreshScanner()
    assert scanner.suffix("void f() { g(") == b");}"
    assert scanner.suffix("int x") == b""
