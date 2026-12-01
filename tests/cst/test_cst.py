from mini_copilot.parsing.cst import parse, tokens


def texts(source: str, **kwargs: bool) -> list[str]:
    return [t.text for t in tokens(parse(source), **kwargs)]


def test_tokens_keep_punctuation_in_order() -> None:
    assert texts("int f(int a) { return a + 1; }") == [
        "int",
        "f",
        "(",
        "int",
        "a",
        ")",
        "{",
        "return",
        "a",
        "+",
        "1",
        ";",
        "}",
    ]


def test_token_offsets_slice_back_to_text() -> None:
    source = 'auto s = "hé";  // ü\nint x;'
    raw = source.encode()
    for tok in tokens(parse(source), comments=True):
        assert raw[tok.start_byte : tok.end_byte].decode() == tok.text


def test_comments_skipped_by_default() -> None:
    source = "int a; /* c */ int b;"
    assert "/* c */" not in texts(source)
    assert "/* c */" in texts(source, comments=True)


def test_header_only_template_code_parses_cleanly() -> None:
    source = "#pragma once\ntemplate <typename T>\nT twice(T x) { return x * 2; }\n"
    tree = parse(source)
    assert not tree.root_node.has_error
    assert texts(source)[:2] == ["#pragma", "once"]


def test_error_flag_is_local_to_the_damage() -> None:
    flagged = {t.text: t.in_error for t in tokens(parse("int a; @ int b;"))}
    assert flagged["@"] is True
    assert flagged["a"] is False
    assert flagged["b"] is False


def test_missing_tokens_only_when_asked() -> None:
    tree = parse("int main() { int x = 1 }")
    assert not any(t.is_missing for t in tokens(tree))
    missing = [t for t in tokens(tree, missing=True) if t.is_missing]
    assert [t.type for t in missing] == [";"]
    assert missing[0].text == ""


def test_blanked_macro_fixes_the_parse() -> None:
    source = "struct v { void swap(v& x) NOEXC; };"
    assert parse(source).root_node.has_error
    assert not parse(source, ["NOEXC"]).root_node.has_error
