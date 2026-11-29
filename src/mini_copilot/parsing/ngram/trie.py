"""Counting trie: every node is one n-gram, spelled by its path from the root.

add() walks one path per start position, so a sequence of length L costs
O(L * depth) and every n-gram of every order up to depth is counted once per
occurrence. count_continuations() then fills in, for each n-gram s, how many
distinct items x were seen right before it (the number of distinct x + s),
which is what Kneser-Ney uses for its lower orders.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from typing import Generic, TypeVar

T = TypeVar("T", bound=Hashable)


class Node(Generic[T]):
    __slots__ = ("children", "count", "cont", "total", "types")

    def __init__(self) -> None:
        self.children: dict[T, Node[T]] | None = None
        self.count = 0  # occurrences of this n-gram (weighted)
        self.cont = 0  # distinct items seen right before it
        self.total = 0  # sum of the children's weights (filled by the model)
        self.types = 0  # children with a positive weight (filled by the model)

    def child(self, item: T) -> Node[T] | None:
        return self.children.get(item) if self.children else None


class Trie(Generic[T]):
    def __init__(self, depth: int) -> None:
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.root: Node[T] = Node()

    def add(self, seq: Sequence[T], weight: int = 1) -> None:
        for start in range(len(seq)):
            node = self.root
            for item in seq[start : start + self.depth]:
                if node.children is None:
                    node.children = {}
                nxt = node.children.get(item)
                if nxt is None:
                    nxt = node.children[item] = Node()
                nxt.count += weight
                node = nxt

    def find(self, seq: Sequence[T]) -> Node[T] | None:
        node: Node[T] | None = self.root
        for item in seq:
            if node is None:
                return None
            node = node.child(item)
        return node

    def count_continuations(self) -> None:
        """Set cont on every node. Walks each subtree x... in step with the root.

        Node (x, s..., c) exists, so (s..., c) does too: it ends at the same
        position and starts later, so a shorter window counted it.
        """
        for _, node in self.walk():
            node.cont = 0
        for top in (self.root.children or {}).values():
            stack: list[tuple[Node[T], Node[T]]] = [(top, self.root)]
            while stack:
                longer, shorter = stack.pop()
                for item, longer_child in (longer.children or {}).items():
                    shorter_child = shorter.children[item]  # type: ignore[index]
                    shorter_child.cont += 1
                    stack.append((longer_child, shorter_child))

    def walk(self) -> Iterator[tuple[int, Node[T]]]:
        """Every node below the root with its depth (= n-gram order)."""
        stack: list[tuple[int, Node[T]]] = [(0, self.root)]
        while stack:
            depth, node = stack.pop()
            if depth:
                yield depth, node
            stack.extend((depth + 1, child) for child in (node.children or {}).values())

    def __len__(self) -> int:
        return sum(1 for _ in self.walk())
