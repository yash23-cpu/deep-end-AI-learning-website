E = tuple(" " * 9)
assert winner(("X", "X", "X", " ", "O", "O", " ", " ", " ")) == "X"
assert winner(("O", "X", "X", " ", "O", "X", " ", " ", "O")) == "O", "diagonals count"
assert winner(E) is None
v, n = minimax(E, "X")
assert v == 0, "tic-tac-toe is a draw with perfect play"
assert n == 549946, f"the full game tree has 549,946 nodes (counting the root); you visited {n}"
va, na = alphabeta(E, "X")
assert va == 0 and na < n / 10, "alpha-beta must return the same value while visiting far fewer nodes"
import random
rng = random.Random(7)
checked = 0
while checked < 40:
    b, p = E, "X"
    for _ in range(rng.randint(1, 6)):
        if terminal_value(b) is not None: break
        b = play(b, rng.choice(moves(b)), p); p = other(p)
    if terminal_value(b) is not None: continue
    assert alphabeta(b, p)[0] == minimax(b, p)[0], "alpha-beta disagrees with minimax"
    checked += 1
win = ("X", "X", " ", "O", "O", " ", " ", " ", " ")
assert mcts_move(win, "X", 1000, seed=1) == 2, "MCTS should take the immediate win"
assert mcts_move(win, "O", 1000, seed=1) == 5, "MCTS should take the immediate win for O too"
blk = ("X", "X", " ", "O", " ", " ", " ", " ", " ")
assert mcts_move(blk, "O", 2000, seed=2) == 2, "MCTS should block X's threat"
print("all good")
