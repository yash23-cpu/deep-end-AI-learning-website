def P(s):
    s = s.replace(".", "0")
    return [[int(s[9 * r + c]) for c in range(9)] for r in range(9)]
ne = lambda x, a, y, b: a != b
def valid_sudoku(sol, grid):
    for r in range(9):
        for c in range(9):
            if grid[r][c]: assert sol[(r, c)] == grid[r][c], "givens must be kept"
    units = [[(r, c) for c in range(9)] for r in range(9)] + [[(r, c) for r in range(9)] for c in range(9)]
    units += [[(br + i, bc + j) for i in range(3) for j in range(3)] for br in (0, 3, 6) for bc in (0, 3, 6)]
    for u in units:
        assert sorted(sol[x] for x in u) == list(range(1, 10)), "every row, column and box must contain 1 to 9"
d, nb = sudoku_csp(P("003020600900305001001806400008102900700000008006708200002609500800203009005010300"))
assert len(nb[(0, 0)]) == 20, "each Sudoku cell has 20 neighbours"
assert ac3(d, nb, ne) and all(len(v) == 1 for v in d.values()), "this easy puzzle is solved by arc consistency alone"
g2 = P("4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......")
d, nb = sudoku_csp(g2)
d0 = {k: set(v) for k, v in d.items()}
sol, nodes = backtrack(d, nb, ne)
assert d == d0, "backtrack must not modify the domains it is given"
assert sol is not None
valid_sudoku(sol, g2)
assert nodes < 2000, "with MRV and arc consistency this puzzle needs only a few hundred assignments"
bad = [row[:] for row in g2]; bad[0][1] = 4
d, nb = sudoku_csp(bad)
assert backtrack(d, nb, ne)[0] is None, "two 4s in the first row: no solution"
for n, ok_exp in [(3, False), (4, True), (8, True)]:
    d, nb, ok = queens_csp(n)
    sol, _ = backtrack(d, nb, ok)
    assert (sol is not None) == ok_exp, f"{n}-queens solvable: {ok_exp}"
    if sol:
        for r1 in range(n):
            for r2 in range(r1 + 1, n):
                assert ok(r1, sol[r1], r2, sol[r2]), "queens attack each other"
cols, steps = min_conflicts_queens(100, 10000, seed=1)
assert cols is not None and len(cols) == 100
assert all(conflicts(cols, r, cols[r]) == 0 for r in range(100)), "min-conflicts must return a conflict-free board"
print("all good")
