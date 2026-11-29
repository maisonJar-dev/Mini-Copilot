"""AST view of the CST: the slot each token fills (see slots.py)."""

from mini_copilot.parsing.ast.slots import Sample, Slot, is_skipped, slot_at, slots

__all__ = ["Sample", "Slot", "is_skipped", "slot_at", "slots"]
