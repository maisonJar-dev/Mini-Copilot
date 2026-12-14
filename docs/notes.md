# CST Implementation

## Problems
**Half-typed code gives almost no context.**
Context is lost or broken by unfinished code. The cursor is looking for what comes next however the context isn't finished as there are incomplete arguments. 


_Solution_: Code typed in real time is almost always incomplete: brackets, strings and #if blocks are left open at the cursor. tree-sitter can't repair several missing tokens at once, so it wraps the unfinished region in an ERROR node, and the AST context at the cursor is lost. To fix this, we scan the text up to the cursor and push every opening bracket ((, [, {) onto a stack. Each closing bracket in the text pops its partner. Brackets inside strings and comments are ignored. Whatever is left on the stack at the cursor is still open, so we append the matching closers after the cursor, innermost first ({ becomes ;} so the last statement is complete), plus any missing */, " or #endif. The parser then sees complete code and builds a real tree. Nothing before the cursor changes, and the added text is never shown to the user or counted as a token.

_Optimisation_: Rescanning the whole prefix on every keystroke is pretty inificient. Instead, the scanner saves checkpoints, copies of its state (open brackets and open #if count), roughly every 4 KB, always at the end of a finished match. On the next keystroke it finds the first byte that changed, resumes from the last checkpoint before it, and scans only from there. As of 2026-11-27, moving the cursor backwards drops the checkpoints to its right, because the scanner only sees the text before the cursor. Once an editor is connected and reports edits to the whole file, those checkpoints can be kept.

**Macros break whole files.**
Since tree-sitter doesn't run the C++ preporocessor it has no idea what **macro** expands to. 
- A **macro** is a find-and-replace rule that runs before the compiler sees code. It is handled by a seperate step called the C preprocessor. 

_Solution_: Undecided 

## How The Tree Works
**tokens()** uses tree-sitters TreeCursor, which is their in-box class for "walking a syntax Tree efficiently" (tree-sitter). The idea behind it is simplistic:
- Go down while you can, 
- When you can't go down, go right, 
- If you can't go right, climb until you can

**Why not recursion**
Noted in online forum resources [1], and [2], the Python call stack is limited to around 1000, which means if we were to recursively travel the tree the call stack could max out on larger files. The solution is using TreeCursor which is a stateful object that allows for max efficiency. 

**Field labels come for free**
While visiting a node `cursor.field_name` tells which slot of the parent the node fills.

**The error flag**
A small stack records the depths where the walk entered an `ERROR` node. 

# AST Implementation 

## My research

Will need a list of nodes regarding the kinds of categories we can 
expect to come to. Nodes should represent categories of our language that 
would have a large impact in normal useage. 

