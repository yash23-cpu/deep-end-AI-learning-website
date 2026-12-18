import re
L=lambda f: open('/tmp/alglab/'+f).read().strip('\n')
def starter(sol, hide=()):
    out=[];lines=sol.split('\n');i=0
    while i<len(lines):
        l=lines[i]
        if l.startswith('def '):
            name=l[4:].split('(')[0]
            i+=1
            while i<len(lines) and (lines[i].startswith(' ') or lines[i]==''): i+=1
            if name in hide: continue
            out.append(l); out.append('    pass'); out.append('')
            continue
        if l.startswith('import') or l.startswith('from') or re.match(r'^[A-Z_]+ = ',l): out.append(l)
        elif l.strip()=='' and out and out[-1]!='': out.append('')
        i+=1
    return '\n'.join(out).rstrip()+'\n'
def lab(title,prompt,sol,test,hide=()):
    s=L(sol); t=L(test)
    for x in (prompt,s,t): assert '${' not in x and '`' not in x.replace('\\`','')
    return 'lab:{title:"%s",pkgs:[],\nprompt:md`%s`,\nstarter:md`%s`,\ntests:md`%s\n`,\nsolution:md`%s\n`}'%(title,prompt,starter(s,hide),t,s)
def rd(m,t,u,req,note=None):
    s='{min:%d,t:"%s",u:"%s",req:%s'%(m,t,u,'true' if req else 'false')
    if note: s+=',note:"%s"'%note
    return s+'}'
CLRS="https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/"
JE="https://jeffe.cs.illinois.edu/teaching/algorithms/"
MIT="https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/"
mods=[]
# ---------------- alg1
mods.append(r'''{id:"alg1",title:"Correctness, recurrences and divide and conquer",
brief:md`x`,
read:[
'''+',\n'.join([
rd(360,"Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, 4th ed., ch. 2–4 (getting started, characterising running times, divide and conquer)",CLRS,True,"Loop invariants, asymptotic notation, recursion trees and the master theorem. Do exercises 2.1-3, 3.3-2 and 4.5-1."),
rd(180,"MIT 6.006 Introduction to Algorithms (Spring 2020), lectures 1–3 and recitations",MIT,True,"Algorithms and computation, the word-RAM model, data structures and sorting."),
rd(90,"Cormen et al., Introduction to Algorithms, 4th ed., ch. 9 (medians and order statistics)",CLRS,False,"Randomised select and the median-of-medians algorithm."),
rd(120,"Jeff Erickson, Algorithms, ch. 1 (recursion), free online",JE,False,"Includes Karatsuba and a lucid treatment of recursion trees."),
rd(60,"Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)","https://arxiv.org/abs/2205.14135",False,"An algorithm that changes no arithmetic, only the order of memory traffic, and speeds up attention several times.")])+r'''],
ex:[
{t:"mc",q:md`Solve $T(n) = 3T(n/3) + n$.`,o:[md`$\Theta(n\log n)$`,md`$\Theta(n)$`,md`$\Theta(n^{\log_3 2})$`,md`$\Theta(n^2)$`],a:0,why:md`$n^{\log_3 3} = n = f(n)$, so this is case 2 of the master theorem: every level of the recursion tree costs $n$ and there are $\log_3 n$ levels.`},
{t:"num",q:md`How many inversions does the list 3, 1, 4, 1, 5, 9, 2, 6 contain? (Equal elements do not form an inversion.)`,a:8,tol:0,why:md`Count, for each element, the smaller elements to its right: 3 has 1, 1, 2 (three); 1 has none; 4 has 1, 2 (two); 1 has none; 5 has 2 (one); 9 has 2, 6 (two); 2 and 6 have none. Total 8.`},
{t:"num",q:md`A divide-and-conquer algorithm makes 5 recursive calls on inputs of half the size and does linear work to combine them. Its running time is $\Theta(n^c)$. Give $c$ to 3 decimal places.`,a:2.3219,tol:5e-4,why:md`$T(n) = 5T(n/2) + \Theta(n)$. Since $n^{\log_2 5}\approx n^{2.32}$ dominates $n$, case 1 gives $c = \log_2 5\approx2.322$.`},
{t:"num",q:md`What is the information-theoretic lower bound on the worst-case number of comparisons needed to sort 6 distinct elements?`,a:10,tol:0,why:md`$\lceil\log_2 6!\rceil = \lceil\log_2 720\rceil = 10$, since $2^9 = 512 < 720\le1024 = 2^{10}$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$n\log n = O(n^{1.01})$`,md`$2^{n+1} = O(2^n)$`,md`$4^n = O(2^n)$`,md`$\log_2(n!) = \Theta(n\log n)$`,"Randomised quickselect runs in O(n) time in the worst case"],a:[0,1,3],why:md`$\log n$ grows slower than any positive power $n^{0.01}$. $2^{n+1} = 2\cdot2^n$. But $4^n/2^n = 2^n\to\infty$. Stirling gives $\log n! = n\log n - O(n)$. Quickselect is linear in *expectation*; its worst case is quadratic.`},
{t:"proof",q:md`Prove that any comparison-based sorting algorithm must make $\Omega(n\log n)$ comparisons in the worst case on inputs of $n$ distinct elements.`,sol:md`Model the algorithm on inputs of size $n$ as a binary decision tree: each internal node is a comparison $a_i < a_j$ with two outcomes, and each leaf is the output permutation. The algorithm must produce a different output for each of the $n!$ orderings of distinct inputs (two orderings sent to the same leaf would be sorted by the same permutation, and that is wrong for at least one of them), so the tree has at least $n!$ leaves. A binary tree of height $h$ has at most $2^h$ leaves, so $2^h\ge n!$ and $h\ge\log_2 n!$.

Now bound $n!$ below: at least $n/2$ of its factors are each at least $n/2$, so $n!\ge(n/2)^{n/2}$ and
$$h\ge\log_2 n!\ge\frac n2\log_2\frac n2 = \frac n2\log_2 n - \frac n2 = \Omega(n\log n).$$
The height of the tree is the worst-case number of comparisons. ∎`}
],
'''+lab("Lab: inversions, quickselect and Karatsuba",r'''Implement three divide-and-conquer algorithms:

1. \`sort_count(a)\`: return \`(sorted_list, inversions)\` by merge sort, counting inversions during the merge as described in the briefing. It must handle a reversed list of 20,000 elements quickly, so no $\Theta(n^2)$ counting.
2. \`quickselect(a, k)\`: return the $k$-th smallest element (0-based) in expected linear time with a random pivot. Do not sort the list (the tests check your source for a call to \`sorted\`). Handle duplicates by partitioning into less, equal and greater.
3. \`karatsuba(x, y)\`: multiply non-negative integers using three recursive products per level, falling back to \`x * y\` only when one of them is a single digit.''',"alg1_sol.py","alg1_test.py")+r'''},''')
# ---------------- alg2
mods.append(r'''{id:"alg2",title:"Graphs: search, topological order and shortest paths",
brief:md`x`,
read:[
'''+',\n'.join([
rd(360,"Cormen et al., Introduction to Algorithms, 4th ed., ch. 20 (elementary graph algorithms) and ch. 22, sections 22.1 and 22.3 (Bellman–Ford, Dijkstra)",CLRS,True,"BFS, DFS, edge classification, topological sort and the two single-source shortest-path algorithms with full correctness proofs."),
rd(300,"Jeff Erickson, Algorithms, ch. 5, 6 and 8 (basic graph algorithms, depth-first search, shortest paths)",JE,True),
rd(300,"MIT 6.006 (Spring 2020), lectures 9–13 (BFS, DFS, weighted shortest paths, Bellman–Ford, Dijkstra)",MIT,False),
rd(150,"Andrej Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd (video)","https://www.youtube.com/watch?v=VMj-3S1tku0",False,"Watch for the topological sort in the backward pass.")])+r'''],
ex:[
{t:"num",q:md`Directed edges with weights: $s\to a$ (4), $s\to b$ (1), $b\to a$ (2), $a\to c$ (1), $b\to c$ (5). What is the shortest distance from $s$ to $c$?`,a:4,tol:0,why:md`$s\to b\to a\to c$ costs $1 + 2 + 1 = 4$, beating $s\to a\to c$ (5) and $s\to b\to c$ (6).`},
{t:"mc",q:md`What is the running time of BFS on a graph stored as adjacency lists?`,o:[md`$\Theta(|V| + |E|)$`,md`$\Theta(|V|^2)$`,md`$\Theta(|E|\log|V|)$`,md`$\Theta(|V||E|)$`],a:0,why:md`Each vertex is enqueued once and each adjacency list is scanned once. $\Theta(|V|^2)$ is the cost with an adjacency matrix.`},
{t:"num",q:md`How many topological orders does the DAG on vertices $a, b, c, d, e, f$ with edges $a\to b$, $a\to c$, $b\to d$, $c\to d$, $d\to e$ have? (Vertex $f$ has no edges.)`,a:12,tol:0,why:md`Without $f$, the order is $a$, then $b$ and $c$ in either order, then $d$, then $e$: 2 orders. The isolated $f$ can go into any of the 6 positions of each, giving $2\times6 = 12$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A directed graph is acyclic if and only if depth-first search finds no back edge","Dijkstra's algorithm is correct with negative edge weights as long as there is no negative cycle","BFS computes shortest paths in an unweighted graph","Every finite DAG has at least one vertex with in-degree zero","A DAG has exactly one topological order"],a:[0,2,3],why:md`Dijkstra can finalise a vertex before a cheaper path through a negative edge is found, even without negative cycles; use Bellman–Ford. A DAG usually has many topological orders.`},
{t:"num",q:md`An adjacency matrix for a graph with $10^6$ vertices stores one bit per entry. How many gigabytes ($10^9$ bytes) does it need?`,a:125,tol:0.01,why:md`$(10^6)^2 = 10^{12}$ bits $= 1.25\times10^{11}$ bytes $= 125$ GB. Adjacency lists for a sparse graph with a few million edges need only tens of megabytes.`},
{t:"proof",q:md`Prove that a finite directed graph has a topological order if and only if it has no directed cycle.`,sol:md`(Only if.) Suppose there is a topological order and a cycle $v_1\to v_2\to\cdots\to v_k\to v_1$. Every edge points forward in the order, so $\text{pos}(v_1) < \text{pos}(v_2) < \cdots < \text{pos}(v_k) < \text{pos}(v_1)$, a contradiction.

(If.) First, every nonempty finite DAG has a vertex of in-degree zero: otherwise start anywhere and keep walking backwards along incoming edges. With finitely many vertices, the walk must revisit a vertex, which exhibits a directed cycle. Now induct on $|V|$. An empty graph has the empty order. Otherwise pick a vertex $v$ of in-degree zero, place it first, and delete it. The remaining graph is still acyclic, so by induction it has a topological order; append it after $v$. Every edge out of $v$ points forward, and no edge points into $v$, so the result is a topological order. (This proof is exactly Kahn's algorithm.) ∎`}
],
'''+lab("Lab: BFS, Kahn's algorithm and Dijkstra",r'''Graphs are dictionaries mapping each vertex to a list of neighbours (\`adj[u] = [v, ...]\`) or, for weighted graphs, of \`(v, weight)\` pairs. A vertex may be missing from the dictionary if it has no outgoing edges.

1. \`bfs_dist(adj, s)\`: return a dict of shortest hop counts from \`s\` to every **reachable** vertex (unreachable vertices are absent).
2. \`topo_sort(n, edges)\`: vertices are \`0..n-1\` and \`edges\` is a list of \`(u, v)\` pairs. Return a list in topological order, or \`None\` if the graph has a cycle. Use Kahn's algorithm.
3. \`dijkstra(adj, s)\`: non-negative weights; return a dict of shortest distances to every reachable vertex. Use \`heapq\` with lazy deletion.

The tests compare your answers with a brute-force Floyd–Warshall computation on random graphs, and run Dijkstra on a 20,000-vertex graph.''',"alg2_sol.py","alg2_test.py")+r'''},''')
# ---------------- alg3
mods.append(r'''{id:"alg3",title:"Dynamic programming: alignment, subsequences and Viterbi",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Cormen et al., Introduction to Algorithms, 4th ed., ch. 14 (dynamic programming)",CLRS,True,"Rod cutting, matrix-chain multiplication, longest common subsequence, and the elements of dynamic programming. Do exercise 14.4-5 (LIS)."),
rd(240,"Jeff Erickson, Algorithms, ch. 3 (dynamic programming)",JE,True,"Includes edit distance and a clear recipe for designing recurrences."),
rd(150,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft: section 2.8 (minimum edit distance) and appendix A (hidden Markov models)","https://web.stanford.edu/~jurafsky/slp3/",True),
rd(180,"Rabiner, A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition (1989)","https://doi.org/10.1109/5.18626",False,"The classic tutorial: forward, Viterbi and Baum–Welch."),
rd(90,"Graves et al., Connectionist Temporal Classification (ICML 2006)","https://www.cs.toronto.edu/~graves/icml_2006.pdf",False,"A forward algorithm over alignments, used to train speech recognisers without frame labels.")])+r'''],
ex:[
{t:"num",q:md`What is the edit distance (unit cost for insertion, deletion and substitution) between *sunday* and *saturday*?`,a:3,tol:0,why:md`Insert a and t after s, then substitute n with r: s(at)u(n→r)day. The lengths differ by 2, so at least two insertions are needed, and the table confirms that two edits are not enough.`},
{t:"num",q:md`What is the length of the longest strictly increasing subsequence of 5, 1, 6, 2, 7, 3, 8, 4, 9?`,a:5,tol:0,why:md`For example 1, 2, 3, 4, 9 or 5, 6, 7, 8, 9. Running the tails algorithm gives a final array of length 5.`},
{t:"mc",q:md`What is the running time of the Viterbi algorithm for an HMM with $S$ states on $T$ observations?`,o:[md`$\Theta(TS^2)$`,md`$\Theta(S^T)$`,md`$\Theta(TS)$`,md`$\Theta(T^2S)$`],a:0,why:md`For each of $T$ time steps and each of $S$ states, it maximises over $S$ predecessors.`},
{t:"num",q:md`0/1 knapsack with capacity 10 and items (weight, value): (5, 10), (4, 40), (6, 30), (3, 50). What is the maximum total value?`,a:90,tol:0,why:md`Take the items of weight 4 and 3 (value 90, weight 7). Every other feasible subset is worse: for example weights 4 + 6 give 70 and 3 + 6 give 80.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`The $\Theta(nW)$ knapsack algorithm runs in time polynomial in the input size`,"The forward algorithm is the Viterbi recursion with max replaced by sum","Memoisation and tabulation of the same recurrence have the same asymptotic running time","At the end of the O(n log n) LIS algorithm, the tails array is itself an increasing subsequence of the input","Edit distance satisfies the triangle inequality"],a:[1,2,4],why:md`$W$ is written in $\log W$ bits, so $nW$ is pseudo-polynomial. The tails array is sorted but its elements need not appear in that order in the input. Edit distance is a metric: editing $a$ to $b$ and then $b$ to $c$ is one way to edit $a$ to $c$.`},
{t:"proof",q:md`Let $D[i][j]$ be the edit distance between the prefixes $a_1\cdots a_i$ and $b_1\cdots b_j$. Prove that for $i, j\ge1$,
$$D[i][j] = \min\big(D[i-1][j] + 1,\ D[i][j-1] + 1,\ D[i-1][j-1] + [a_i\ne b_j]\big).$$`,sol:md`View an edit sequence as an **alignment**: a sequence of columns, each pairing a character of $a$ with a character of $b$ (match or substitution, cost $[a\ne b]$), a character of $a$ with a gap (deletion, cost 1), or a gap with a character of $b$ (insertion, cost 1), using both strings in order. Its cost is the number of edits.

($\le$) Each option on the right extends an optimal alignment of smaller prefixes by one column: deleting $a_i$, inserting $b_j$, or pairing $a_i$ with $b_j$. Each gives a valid alignment of $a_{1..i}$ with $b_{1..j}$ of the stated cost, so the optimum is at most each of them.

($\ge$) Take an optimal alignment of $a_{1..i}$ with $b_{1..j}$ and look at its last column. It is one of three kinds. If it deletes $a_i$, the remaining columns align $a_{1..i-1}$ with $b_{1..j}$ and cost at least $D[i-1][j]$, so the total is at least $D[i-1][j] + 1$. The insertion case is symmetric. If it pairs $a_i$ with $b_j$, the rest costs at least $D[i-1][j-1]$, for a total of at least $D[i-1][j-1] + [a_i\ne b_j]$. In every case the optimum is at least the minimum on the right. ∎`}
],
'''+lab("Lab: edit distance, LIS and Viterbi",r'''1. \`edit_distance(a, b)\`: return \`(distance, ops)\` with unit costs, where \`ops\` is the alignment as a list of \`"M"\` (match), \`"S"\` (substitute), \`"D"\` (delete a character of \`a\`) and \`"I"\` (insert a character of \`b\`). The tests replay your \`ops\` and check that they cost exactly the distance.
2. \`lis_length(a)\`: the length of the longest strictly increasing subsequence, in $O(n\log n)$ with \`bisect\`.
3. \`viterbi(log_pi, log_A, log_B, obs)\`: all arguments are log-probabilities as nested lists: \`log_pi[s]\`, \`log_A[r][s]\` for the transition $r\to s$, \`log_B[s][o]\` for emissions. Return \`(path, logprob)\`: the most probable state sequence and its log-probability. The tests compare with exhaustive search over all state sequences.''',"alg3_sol.py","alg3_test.py")+r'''},''')
# ---------------- alg4
mods.append(r'''{id:"alg4",title:"Heaps, hashing and approximate search",
brief:md`x`,
read:[
'''+',\n'.join([
rd(240,"Cormen et al., Introduction to Algorithms, 4th ed., ch. 6 (heapsort) and ch. 11 (hash tables)",CLRS,True,"Heaps, priority queues, linear-time heapify, universal hashing and open addressing."),
rd(240,"Leskovec, Rajaraman and Ullman, Mining of Massive Datasets, ch. 3 (finding similar items)","http://www.mmds.org/",True,"Shingling, MinHash, LSH banding and the S-curve. The book is free."),
rd(60,"Lee et al., Deduplicating Training Data Makes Language Models Better (2021)","https://arxiv.org/abs/2107.06499",True,"MinHash near-duplicate removal applied to pretraining corpora, with measured effects on memorisation."),
rd(90,"Malkov and Yashunin, Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (2016)","https://arxiv.org/abs/1603.09320",False),
rd(60,"Meister, Cotterell and Vieira, If Beam Search is the Answer, What was the Question? (2020)","https://arxiv.org/abs/2010.02650",False)])+r'''],
ex:[
{t:"mc",q:md`In a binary heap stored in a 0-based array, where are the children of index $i$?`,o:[md`$2i + 1$ and $2i + 2$`,md`$2i$ and $2i + 1$`,md`$i + 1$ and $i + 2$`,md`$\lfloor i/2\rfloor$ and $\lfloor i/2\rfloor + 1$`],a:0,why:md`With the root at 0, the children are $2i + 1$ and $2i + 2$ and the parent is $\lfloor(i-1)/2\rfloor$. The $2i, 2i + 1$ convention is for 1-based arrays.`},
{t:"num",q:md`LSH with $b = 20$ bands of $r = 5$ rows. What is the probability that two documents with Jaccard similarity $0.5$ become candidates? (3 decimal places)`,a:0.47005,tol:1e-3,why:md`$1 - (1 - 0.5^5)^{20} = 1 - (31/32)^{20}\approx0.470$. Similarity 0.5 sits just below the threshold $(1/20)^{1/5}\approx0.55$.`},
{t:"num",q:md`A Bloom filter has 12 bits per stored item. Rounded to the nearest integer, how many hash functions minimise its false-positive rate?`,a:8,tol:0,why:md`$k = (m/n)\ln2 = 12\times0.693\approx8.32$, so 8.`},
{t:"num",q:md`Two sets have Jaccard similarity $0.5$. What is the standard error of a MinHash estimate with $k = 100$ hash functions?`,a:0.05,tol:1e-6,why:md`Each coordinate agrees with probability $J$, independently, so the estimate is a mean of Bernoulli($J$) variables with standard error $\sqrt{J(1-J)/k} = \sqrt{0.25/100} = 0.05$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Beam search with beam width 1 is greedy decoding","Beam search with a large enough fixed width always returns the most probable sequence of any length","Without length normalisation, beam search scores favour shorter sequences","Building a binary heap from n items takes O(n) time","A Bloom filter can report that an inserted item is absent"],a:[0,2,3],why:md`A fixed width can still prune the optimal prefix early. Bloom filters have false positives but never false negatives.`},
{t:"proof",q:md`Let $A$ and $B$ be nonempty finite subsets of a universe $U$, and let $\pi$ be a uniformly random permutation of $U$. Prove that $\Pr[\min\pi(A) = \min\pi(B)] = J(A, B) = \frac{|A\cap B|}{|A\cup B|}$.`,sol:md`Let $x^\ast$ be the element of $A\cup B$ with the smallest value $\pi(x^\ast)$. Since $\pi$ is a uniformly random permutation, its restriction to $A\cup B$ orders those elements uniformly at random, so $x^\ast$ is uniformly distributed on $A\cup B$.

If $x^\ast\in A\cap B$, then $x^\ast$ achieves the minimum of $\pi$ over both $A$ and $B$, so $\min\pi(A) = \min\pi(B)$. If $x^\ast\in A\setminus B$, then $\min\pi(A) = \pi(x^\ast)$, while every element of $B$ lies in $A\cup B$ and differs from $x^\ast$, so $\min\pi(B) > \pi(x^\ast)$ and the minima differ. The case $x^\ast\in B\setminus A$ is symmetric. Hence the minima agree exactly when $x^\ast\in A\cap B$, which has probability $|A\cap B|/|A\cup B|$. ∎`}
],
'''+lab("Lab: top-k, beam search and MinHash",r'''1. \`topk(xs, k)\`: the \`k\` largest items of any iterable, largest first, using a min-heap of size \`k\` (\`heapq\`).
2. \`beam_search(step_fn, bos, eos, k, maxlen)\`: \`step_fn(seq)\` takes a tuple of tokens and returns a dict mapping each next token to its log-probability. Start from the hypothesis \`(bos,)\` with score 0. For up to \`maxlen\` steps, extend every live hypothesis by every token; an extension ending in \`eos\` is **finished** and set aside; keep the \`k\` best unfinished extensions as the new live set. Return up to \`k\` finished \`(sequence, score)\` pairs, best first.
3. \`minhash_sig(s, num_perm, seed=0)\`: for a set of integers, draw \`num_perm\` hash functions $h(x) = (ax + b)\bmod P$ with \`P\` $= 2^{61} - 1$, using \`rng = random.Random(seed)\` and, for each function in turn, \`a = rng.randrange(1, P)\` then \`b = rng.randrange(0, P)\`. Return the list of minima.
4. \`est_jaccard(sig1, sig2)\`: the fraction of agreeing coordinates.
5. \`lsh_prob(s, b, r)\`: the candidate probability for similarity \`s\` with \`b\` bands of \`r\` rows.''',"alg4_sol.py","alg4_test.py")+r'''},''')
# ---------------- alg5
mods.append(r'''{id:"alg5",title:"Complexity, reductions and NP-hardness in AI",
brief:md`x`,
read:[
'''+',\n'.join([
rd(360,"Cormen et al., Introduction to Algorithms, 4th ed., ch. 34 (NP-completeness) and sections 35.1 and 35.3 (vertex cover, set cover)",CLRS,True),
rd(240,"Jeff Erickson, Algorithms, ch. 12 (NP-hardness)",JE,True,"An unusually clear account of reductions, with many worked gadgets."),
rd(300,"Sipser, Introduction to the Theory of Computation, 3rd ed., ch. 7 (time complexity)","https://math.mit.edu/~sipser/book.html",False),
rd(120,"Karp, Reducibility Among Combinatorial Problems (1972)","https://doi.org/10.1007/978-1-4684-2001-2_9",False,"The paper that showed NP-completeness is everywhere."),
rd(60,"Blum and Rivest, Training a 3-Node Neural Network is NP-Complete (1992)","https://doi.org/10.1016/S0893-6080(05)80010-3",False)])+r'''],
ex:[
{t:"mc",q:md`You want to prove that a new problem $B$ is NP-hard. Which reduction do you exhibit?`,o:[md`A polynomial-time reduction from a known NP-hard problem (such as 3-SAT) to $B$`,md`A polynomial-time reduction from $B$ to 3-SAT`,md`An exponential-time algorithm for $B$`,md`A proof that $B$ is in NP`],a:0,why:md`$\text{3-SAT}\le_pB$ means a fast algorithm for $B$ would solve 3-SAT fast, so $B$ is at least as hard. Reducing $B$ to 3-SAT shows only that $B$ is no harder than 3-SAT.`},
{t:"num",q:md`Greedy set cover is run on an instance whose largest set has 4 elements. What is its guaranteed approximation ratio $H(4)$? (3 decimal places)`,a:2.08333,tol:1e-3,why:md`$H(4) = 1 + \tfrac12 + \tfrac13 + \tfrac14 = \tfrac{25}{12}\approx2.083$.`},
{t:"multi",q:md`Which decision problems are NP-complete? Select all that apply.`,o:["SAT","Vertex cover (is there a cover of size at most k?)","Shortest path (is there a path of length at most k?)","2-SAT","Knapsack (is there a subset of value at least V and weight at most W?)"],a:[0,1,4],why:md`Shortest path is solvable by Dijkstra or Bellman–Ford, and 2-SAT in linear time via strongly connected components, so both are in P.`},
{t:"mc",q:md`What did Blum and Rivest (1992) prove?`,o:["Deciding whether a 3-node network of threshold units can fit a given training set is NP-complete","Gradient descent cannot train neural networks","Neural networks with 3 nodes are universal approximators","Training any neural network is undecidable"],a:0,why:md`It is a worst-case hardness result for exact fitting. It says nothing about the typical instances that gradient methods handle well in practice.`},
{t:"num",q:md`A graph has 10 vertices and its largest independent set has 4 vertices. What is the size of its smallest vertex cover?`,a:6,tol:0,why:md`$S$ is independent if and only if $V\setminus S$ is a vertex cover, so the minimum cover has size $10 - 4 = 6$.`},
{t:"proof",q:md`Prove that in any graph $G = (V, E)$, a set $S\subseteq V$ is independent if and only if $V\setminus S$ is a vertex cover. Conclude that Independent Set $\le_p$ Vertex Cover.`,sol:md`(⇒) Let $S$ be independent and $\{u, v\}\in E$. Not both $u$ and $v$ lie in $S$, so at least one lies in $V\setminus S$: every edge is covered.

(⇐) Let $V\setminus S$ be a vertex cover and suppose $u, v\in S$ with $\{u, v\}\in E$. Then neither endpoint is in $V\setminus S$, so the edge is uncovered, a contradiction. Hence $S$ is independent.

Reduction: map an instance $(G, k)$ of Independent Set ("is there an independent set of size at least $k$?") to $(G, |V| - k)$ of Vertex Cover ("is there a cover of size at most $|V| - k$?"). This is computable in polynomial time. If $S$ is independent with $|S|\ge k$, then $V\setminus S$ is a cover of size at most $|V| - k$. Conversely, if $C$ is a cover with $|C|\le|V| - k$, then $V\setminus C$ is independent with size at least $k$. So the answers agree. ∎`}
],
'''+lab("Lab: a DPLL SAT solver and greedy set cover",r'''1. \`dpll(clauses, n)\`: clauses use the DIMACS convention: a list of lists of nonzero integers, where \`3\` means $x_3$ and \`-3\` means $\neg x_3$, over variables \`1..n\`. Return a satisfying assignment as a dict \`{var: bool}\` covering **every** variable \`1..n\`, or \`None\` if the formula is unsatisfiable. Implement unit propagation and branching; write any helpers you like. The tests include a planted 60-variable instance and the pigeonhole formula for 5 pigeons in 4 holes.
2. \`greedy_set_cover(universe, sets)\`: \`sets\` is a list of Python sets. Return the list of chosen indices in the order greedy picks them, always taking the set that covers the most uncovered elements (ties to the lowest index), or \`None\` if the sets cannot cover the universe.''',"alg5_sol.py","alg5_test.py",hide=("simplify",))+r'''}''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"mc",q:md`Solve $T(n) = 8T(n/2) + n^2$.`,o:[md`$\Theta(n^3)$`,md`$\Theta(n^2\log n)$`,md`$\Theta(n^2)$`,md`$\Theta(n^{8})$`],a:0,why:md`$n^{\log_2 8} = n^3$ polynomially dominates $n^2$, so the leaves dominate (case 1).`},
{t:"num",q:md`How many inversions does 4, 3, 2, 1, 5 contain?`,a:6,tol:0,why:md`The first four elements are fully reversed, giving $\binom42 = 6$ inversions, and 5 is larger than everything before it.`},
{t:"num",q:md`In a $3\times3$ grid graph (each cell joined to its horizontal and vertical neighbours), how many vertices are at BFS distance exactly 2 from a corner?`,a:3,tol:0,why:md`From $(0,0)$: $(2,0)$, $(1,1)$ and $(0,2)$.`},
{t:"num",q:md`What is the edit distance (unit costs) between *flaw* and *lawn*?`,a:2,tol:0,why:md`Delete f and insert n at the end. One edit cannot work, because the strings differ in four aligned positions and have equal length.`},
{t:"num",q:md`A Bloom filter has 8 bits per item and 6 hash functions. What is its false-positive rate, to 4 decimal places?`,a:0.021577,tol:2e-4,why:md`$(1 - e^{-6/8})^6 = (1 - e^{-0.75})^6\approx0.5276^6\approx0.0216$.`},
{t:"mc",q:md`Which statement is correct?`,o:["If any NP-complete problem has a polynomial-time algorithm, then P = NP","NP is the set of problems that cannot be solved in polynomial time","Every NP-hard problem is in NP","It has been proved that P ≠ NP"],a:0,why:md`Every problem in NP reduces to any NP-complete problem, so a polynomial algorithm for one gives one for all. The halting problem is NP-hard but not in NP, and P versus NP is open.`},
{t:"num",q:md`For LSH with $b = 16$ bands of $r = 4$ rows, compute the approximate threshold $(1/b)^{1/r}$.`,a:0.5,tol:1e-6,why:md`$(1/16)^{1/4} = 1/2$.`},
{t:"proof",q:md`Let $G$ be a directed graph with non-negative edge weights. Prove that when Dijkstra's algorithm extracts a vertex $u$ from the priority queue, its tentative distance $d(u)$ equals the true shortest distance $\delta(s, u)$.`,sol:md`Throughout, $d(v)\ge\delta(s, v)$ for every $v$, because every tentative distance is the length of some actual path. Suppose for contradiction that $u$ is the first vertex extracted with $d(u) > \delta(s, u)$. Clearly $u\ne s$, since $d(s) = 0 = \delta(s, s)$. Let $P$ be a shortest path from $s$ to $u$. When $u$ is extracted, $s$ is finished and $u$ is not, so $P$ has a first edge $x\to y$ with $x$ finished and $y$ not.

Since $x$ was extracted before $u$, by minimality of $u$ we have $d(x) = \delta(s, x)$, and when $x$ was extracted it relaxed $x\to y$, so $d(y)\le\delta(s, x) + w(x, y) = \delta(s, y)$, the last step because $P$'s prefix to $y$ is a shortest path. Hence $d(y) = \delta(s, y)$.

Weights are non-negative, so the rest of $P$ from $y$ to $u$ has non-negative length and $\delta(s, y)\le\delta(s, u)$. Therefore
$$d(y) = \delta(s, y)\le\delta(s, u) < d(u).$$
But the algorithm extracts the unfinished vertex with the smallest tentative distance, and $y$ is unfinished with $d(y) < d(u)$, so it would have extracted $y$ before $u$. (If $y = u$, then $d(u) = \delta(s, u)$ directly.) This contradiction proves the claim. ∎`}
]},'''
project=r'''project:{hours:12,title:"Deduplicate a pretraining corpus",
brief:md`Build the near-duplicate detection stage of a real pretraining data pipeline, measure it honestly, and show what deduplication does to a model.

**Data.** At least 200,000 documents of web or encyclopaedic text, for example a slice of a public pretraining dataset (C4, FineWeb or Wikipedia dumps), or a code corpus.

**Requirements**

1. **Exact duplicates.** Remove exact duplicates (after whitespace normalisation) with a Bloom filter sized for a 0.1% false-positive rate. Report the memory used, and compare the measured false-positive rate with the formula from module 4.
2. **Near duplicates.** Shingle each document into word 5-grams, hash the shingles with a strong hash, compute MinHash signatures (128 to 256 functions), and use LSH banding to find candidate pairs. Choose $b$ and $r$ for a threshold near Jaccard 0.8, and justify the choice with the S-curve.
3. **Measure it.** Sample at least 500 candidate pairs and 500 random non-candidate pairs, compute their exact Jaccard similarity, and report precision and recall at the 0.8 threshold with confidence intervals (DE 201). Plot the empirical candidate probability against true similarity on top of the theoretical S-curve.
4. **Cluster.** Treat candidate pairs above the threshold as edges and keep one document per connected component (BFS or union–find, module 2). Report the size distribution of the clusters and show the three largest.
5. **Scale.** Report wall-clock time and peak memory for each stage, and the asymptotic cost of each in terms of the number of documents and their length.
6. **Effect on a model (optional but recommended).** Train two small bigram or character-level models (or a tiny transformer if you have the compute) on the corpus before and after deduplication, and compare held-out perplexity and the rate at which they reproduce training passages verbatim.

**Write-up (three pages):** the pipeline, the parameter choices with their justification, the measured precision and recall, what kinds of near duplicate you found (boilerplate, mirrors, templated pages), and what you would change at a hundred times the scale.`,
rubric:["Bloom filter sized from the formula, with the measured false-positive rate compared to theory","MinHash and LSH implemented with b and r justified by the S-curve","Precision and recall measured against exact Jaccard, with intervals","Near-duplicate clusters found with a graph algorithm","Running time and memory reported for every stage, with asymptotic costs","Clear discussion of what was found and how it would scale"]}
});'''
head=r'''DE.course({
id:"alg",code:"DE 203",zone:2,order:3,title:"Algorithms",
tagline:"Correctness, recurrences, graphs, dynamic programming, hashing and approximate search, and the theory of what cannot be computed efficiently.",
modeled:[["MIT 6.006 Introduction to Algorithms (Spring 2020)","https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/"],["UIUC CS 374 Algorithms and Models of Computation (Jeff Erickson)","https://jeffe.cs.illinois.edu/teaching/algorithms/"]],
texts:[["Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, 4th ed. (MIT Press)","https://mitpress.mit.edu/9780262046305/introduction-to-algorithms/"],["Jeff Erickson, Algorithms (free)","https://jeffe.cs.illinois.edu/teaching/algorithms/"],["Leskovec, Rajaraman and Ullman, Mining of Massive Datasets (free)","http://www.mmds.org/"]],
prereq:["py"],
intro:md`Machine learning is computation, and computation has a cost. This course teaches you to prove that an algorithm is correct, to derive what it costs, and to recognise when no efficient exact algorithm is likely to exist. Those are the skills behind every efficient attention kernel, tokeniser, decoder, retrieval index and data pipeline you will meet later.

It follows MIT's 6.006 and Erickson's *Algorithms*, with the examples chosen for AI: inversion counting as Kendall's tau for evaluating rankings, topological sort as the backbone of autodiff, Viterbi and edit distance from speech recognition, beam search for decoding, MinHash and LSH for deduplicating pretraining data, and the NP-hardness results that explain why so much of AI is heuristic.

**Format.** Five modules, each with a Python lab tested against brute force: divide and conquer, graph algorithms, dynamic programming, heaps and hashing for approximate search, and a small SAT solver.`,
modules:[
'''
src=head+',\n'.join(m.rstrip().rstrip(',') for m in mods)+'\n],\n'+exam+'\n'+project+'\n'
open('/home/user/deepend/content/2-3-alg.js','w').write(src)
print(len(src))
print(starter(L('alg4_sol.py'))); print(starter(L('alg5_sol.py'),('simplify',)))
