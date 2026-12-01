from mini_copilot.parsing.ast import Slot, SlotModel, slot_at, slots
from mini_copilot.parsing.cst import Frame, parse
from mini_copilot.parsing.cst.repair import CheckpointScanner


def training_slot(source: str, text: str) -> Slot:
    return next(s.slot for s in slots(parse(source)) if s.token.text == text)


def live_slot(prefix: str) -> Slot:
    return slot_at(parse(prefix, repair=True), len(prefix.encode()))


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


def slot_model() -> SlotModel:
    model = SlotModel(depth=4)
    model.train(parse("int f(int a, int b) { return a + b; }\nint g(int c) { return c * d; }"))
    model.fit()
    return model


def test_slot_model_predicts_from_the_slot() -> None:
    model = slot_model()
    operand = live_slot("int h(int x) { return x + ")
    assert model.kind(operand) == "identifier"
    assert {w for w, _ in model.suggest(operand, k=2)} == {"b", "d"}
    after_return = [w for w, _ in model.suggest(live_slot("int h(int x) { return "), k=3)]
    assert after_return[0] == ";"  # the closing ; sits directly in return_statement too


def test_slot_model_filters_by_typed_prefix_and_backs_off() -> None:
    model = slot_model()
    slot = live_slot("int h(int x) { return ")
    assert [w for w, _ in model.suggest(slot, k=1, prefix="c")] == ["c"]
    assert model.suggest(slot, k=3, prefix="zzz") == []
    assert model.prob(slot, "a") > 0


def test_repair_gives_real_context_at_the_cursor() -> None:
    prefix = "int main() {\n  int x = 1;\n  x = foo("
    assert len(slot_at(parse(prefix), len(prefix)).frames) == 1  # unrepaired: only translation_unit
    slot = live_slot(prefix)
    assert not slot.in_error
    assert [f.type for f in slot.frames[-2:]] == ["call_expression", "argument_list"]


def test_repair_with_a_checkpoint_scanner_matches_a_fresh_scan() -> None:
    scanner = CheckpointScanner()
    prefix = "int main() {\n  x = foo("
    for end in range(1, len(prefix) + 1):
        tree = parse(prefix[:end], repair=True, scanner=scanner)
    assert slot_at(tree, len(prefix)) == live_slot(prefix)
