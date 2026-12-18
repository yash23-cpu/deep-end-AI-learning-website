import math, random
lex = {("NP", "I"): 0.3, ("V", "saw"): 1.0, ("Det", "the"): 1.0, ("N", "man"): 0.6, ("N", "telescope"): 0.4, ("P", "with"): 1.0, ("NP", "she"): 0.1}
bin_ = {("S", "NP", "VP"): 1.0, ("VP", "V", "NP"): 0.7, ("VP", "VP", "PP"): 0.3, ("NP", "Det", "N"): 0.4, ("NP", "NP", "PP"): 0.2, ("PP", "P", "NP"): 1.0}
w = "I saw the man with the telescope".split()
lp, tree = cky(w, lex, bin_)
def leaves(t): return [t[1]] if isinstance(t[1], str) else leaves(t[1]) + leaves(t[2])
assert leaves(tree) == w and tree[0] == "S"
np_ = lambda noun, pn: 0.4 * 1.0 * pn
p_pp = 1.0 * 1.0 * np_("telescope", 0.4)
p_obj = np_("man", 0.6)
verb_attach = 1.0 * 0.3 * 0.3 * 0.7 * 1.0 * p_obj * p_pp
noun_attach = 1.0 * 0.3 * 0.7 * 1.0 * 0.2 * p_obj * p_pp
assert abs(lp - math.log(max(verb_attach, noun_attach))) < 1e-9, "CKY returns the log-probability of the best parse"
assert tree[2][0] == "VP" and tree[2][2][0] == "PP", "with these probabilities the PP attaches to the verb"
assert abs(inside(w, lex, bin_) - (verb_attach + noun_attach)) < 1e-15, "the inside algorithm sums over both parses"
assert cky("saw I".split(), lex, bin_)[1] is None, "no parse returns (-inf, None)"
assert is_projective([2, 0, 2]) and not is_projective([3, 4, 0, 3]), "crossing arcs make a tree non-projective"
def random_projective(n, rng):
    heads = [None] * (n + 1)
    def build(lo, hi, parent):
        if lo > hi: return
        r = rng.randint(lo, hi)
        heads[r] = parent
        build(lo, r - 1, r); build(r + 1, hi, r)
    build(1, n, 0)
    return heads[1:]
rng = random.Random(0)
for _ in range(200):
    n = rng.randint(1, 12)
    h = random_projective(n, rng)
    assert is_projective(h)
    tr = arc_standard_oracle(h)
    assert len(tr) == 2 * n, "arc-standard uses exactly 2n transitions"
    assert apply_transitions(n, tr) == h, f"the oracle's transitions must rebuild the tree {h}"
assert uas([2, 0, 2, 3], [2, 0, 2, 2]) == 0.75
print("all good")
