from mini_copilot.parsing.cst import Frame, ast_context, parse, parse_prefix, tokens
from mini_copilot.parsing.cst.repair import CheckpointScanner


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


def test_ast_context_inside_expression() -> None:
    source = "int f(int a) { return a + b; }"
    ctx = ast_context(parse(source), source.index("b") + 1)
    assert ctx.token is not None
    assert (ctx.token.text, ctx.token.field) == ("b", "right")
    assert ctx.frames[-1] == Frame("binary_expression", None)
    assert Frame("compound_statement", "body") in ctx.frames
    assert not ctx.in_error


def test_ast_context_mid_token_picks_the_token_being_typed() -> None:
    source = "int f() { return value; }"
    ctx = ast_context(parse(source), source.index("value") + 3)
    assert ctx.token is not None and ctx.token.text == "value"


def test_ast_context_key_is_hashable_and_bounded() -> None:
    source = "int f() { if (x) { return 1; } }"
    ctx = ast_context(parse(source), source.index("1") + 1)
    assert len(ctx.key(2)) == 2
    assert ctx.key(0) == ()
    assert hash(ctx.key(3)) == hash(ctx.key(3))


def test_ast_context_on_empty_source() -> None:
    ctx = ast_context(parse(""), 0)
    assert ctx.token is None
    assert ctx.frames == (Frame("translation_unit", None),)


def test_blanked_macro_fixes_the_parse() -> None:
    source = "struct v { void swap(v& x) NOEXC; };"
    assert parse(source).root_node.has_error
    assert not parse(source, ["NOEXC"]).root_node.has_error


def test_parse_prefix_gives_real_context_at_the_cursor() -> None:
    prefix = "int main() {\n  int x = 1;\n  x = foo("
    assert ast_context(parse(prefix), len(prefix)).frames[-1].type == "ERROR"
    ctx = ast_context(parse_prefix(prefix), len(prefix))
    assert not ctx.in_error
    assert [f.type for f in ctx.frames[-2:]] == ["call_expression", "argument_list"]


def test_parse_prefix_accepts_a_checkpoint_scanner() -> None:
    scanner = CheckpointScanner()
    prefix = "int main() {\n  x = foo("
    for end in range(1, len(prefix) + 1):
        tree = parse_prefix(prefix[:end], scanner=scanner)
    ctx = ast_context(tree, len(prefix))
    assert [f.type for f in ctx.frames[-2:]] == ["call_expression", "argument_list"]
