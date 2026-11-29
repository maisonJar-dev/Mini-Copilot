from mini_copilot.parsing.ast import Slot, slot_at, slots
from mini_copilot.parsing.cst import Frame, parse, parse_prefix


def training_slot(source: str, text: str) -> Slot:
    return next(s.slot for s in slots(parse(source)) if s.token.text == text)


def live_slot(prefix: str) -> Slot:
    return slot_at(parse_prefix(prefix), len(prefix.encode()))


def test_slots_cover_every_token_in_order() -> None:
    source = "int f(int a) { return a + 1; }"
    assert [s.token.text for s in slots(parse(source))] == [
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


def test_operand_slot_keeps_its_field() -> None:
    slot = training_slot("int f(int a) { return a + b; }", "b")
    assert slot.frames[-1] == Frame("binary_expression", None)
    assert slot.field == "right"


def test_node_opened_by_the_token_is_dropped() -> None:
    slot = training_slot("int f() { return 1; }", "return")
    assert slot.frames[-1] == Frame("compound_statement", "body")
    assert all(f.type != "return_statement" for f in slot.frames)


def test_first_token_of_file_has_no_frames() -> None:
    first = next(slots(parse("int x;")))
    assert first.slot.frames == ()


def test_empty_source_yields_nothing() -> None:
    assert list(slots(parse(""))) == []


def test_live_slot_matches_training_for_missing_operand() -> None:
    full = "int f(int a) { return a + b; }"
    assert live_slot("int f(int a) { return a + ") == training_slot(full, "b")


def test_live_slot_matches_training_at_statement_start() -> None:
    full = "int f() {\n  return 1;\n}"
    assert live_slot("int f() {\n  ") == training_slot(full, "return")


def test_live_slot_matches_training_inside_call_arguments() -> None:
    full = "int main() {\n  x = foo(y);\n}"
    assert live_slot("int main() {\n  x = foo(") == training_slot(full, "y")


def test_error_tokens_are_kept_and_flagged() -> None:
    flagged = {s.token.text: s.slot.in_error for s in slots(parse("int a; @ int b;"))}
    assert flagged["@"] is True
    assert flagged["b"] is False


def test_live_slot_descends_into_error_regions() -> None:
    source = "int a; @ int b;"
    assert slot_at(parse(source), source.index("@")).in_error
