from mini_copilot.parsing.cst.macros import blank_macros


def test_blank_macros_keeps_length_and_newlines() -> None:
    source = 'PUGI_FN void f() NOEXC;\nWARN("-Wx (y)")\nint a;'
    blanked = blank_macros(source, ["PUGI_FN", "NOEXC", "WARN"])
    assert len(blanked) == len(source.encode())
    assert blanked.split(b"\n")[0] == b"        void f()      ;"
    assert blanked.split(b"\n")[1].strip() == b""
    assert blanked.count(b"\n") == source.count("\n")


def test_blank_macros_skips_definitions_comments_and_strings() -> None:
    source = '#define NOEXC noexcept\n// NOEXC here\nconst char* s = "NOEXC";\nvoid f() NOEXC;'
    blanked = blank_macros(source, ["NOEXC"]).decode()
    assert blanked.count("NOEXC") == 3
    assert blanked.endswith("void f()      ;")
