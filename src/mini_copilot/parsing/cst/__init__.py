"""The shared parser: tree-sitter CST plus optional macro blanking and prefix repair.

The AST view and the n-gram models only read trees and tokens from here, so
either can run on a plain parse(source) with both clean-up steps off.
"""

from mini_copilot.parsing.cst.parser import Frame, Token, parse, tokens

__all__ = ["Frame", "Token", "parse", "tokens"]
