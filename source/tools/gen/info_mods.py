import re, sys
sys.path.insert(0,'/tmp/gen')
L=lambda f: open('/tmp/infolab/'+f).read().strip('\n')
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
def lab(title,prompt,sol,test,pkgs=("numpy",),hide=()):
    s=L(sol); t=L(test)
    for x in (prompt,s,t): assert '${' not in x and '`' not in x.replace('\\`','')
    pk='['+','.join('"%s"'%p for p in pkgs)+']'
    return 'lab:{title:"%s",pkgs:%s,\nprompt:md`%s`,\nstarter:md`%s`,\ntests:md`%s\n`,\nsolution:md`%s\n`}'%(title,pk,prompt,starter(s,hide),t,s)
def rd(m,t,u,req,note=None):
    s='{min:%d,t:"%s",u:"%s",req:%s'%(m,t,u,'true' if req else 'false')
    if note: s+=',note:"%s"'%note
    return s+'}'
CT="https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X"
MK="https://www.inference.org.uk/itila/book.html"
PW="https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf"
mods=[]
mods.append(r'''{id:"info1",title:"Entropy, conditional entropy and mutual information",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 2 (sections 2.1–2.6 and 2.8)",CT,True,"Entropy, joint and conditional entropy, relative entropy, mutual information, the chain rules and Jensen's inequality. Do problems 2.1, 2.2 and 2.6."),
rd(180,"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 2 and ch. 8 (free online)",MK,True,"Probability, entropy and dependent random variables, with MacKay's characteristically vivid examples."),
rd(90,"Shannon, A Mathematical Theory of Communication (1948), part I","https://doi.org/10.1002/j.1538-7305.1948.tb01338.x",False,"Read the founding paper itself. Section 6 derives entropy from three axioms."),
rd(60,"Kevin Murphy, Probabilistic Machine Learning: An Introduction, ch. 6 (information theory)","https://probml.github.io/pml-book/book1.html",False,"A compact machine-learning-oriented summary, including the estimation problems.")])+r'''],
ex:[
{t:"num",q:md`What is the entropy, in bits, of the distribution $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$?`,a:1.75,tol:1e-9,why:md`$\tfrac12\cdot1 + \tfrac14\cdot2 + 2\cdot\tfrac18\cdot3 = 1.75$ bits.`},
{t:"num",q:md`$X$ is a fair bit, and $Y$ equals $X$ flipped with probability $0.3$. What is $I(X; Y)$ in bits? (4 decimal places)`,a:0.118709,tol:2e-4,why:md`$Y$ is also a fair bit, so $I = H(Y) - H(Y\mid X) = 1 - h(0.3)\approx1 - 0.8813 = 0.1187$.`},
{t:"mc",q:md`$H(X\mid Y) = 0$. What follows?`,o:[md`$X$ is a function of $Y$`,md`$X$ and $Y$ are independent`,md`$Y$ is a function of $X$`,md`$H(X) = 0$`],a:0,why:md`Zero conditional entropy means that for each value of $Y$ there is no uncertainty left about $X$, so $X = g(Y)$ almost surely. $Y$ need not be a function of $X$.`},
{t:"multi",q:md`Which statements are true for all discrete random variables? Select all that apply.`,o:[md`$H(X, Y) = H(X) + H(Y\mid X)$`,md`$I(X; Y) = I(Y; X)$`,md`$H(Y\mid X = x)\le H(Y)$ for every value $x$`,md`$H(X, Y)\le H(X) + H(Y)$`,md`$I(X; Y)$ can be negative when $X$ and $Y$ are anti-correlated`],a:[0,1,3],why:md`Conditioning reduces entropy only on average: a particular observation can increase uncertainty. Mutual information is a KL divergence and is never negative, whatever the sign of the correlation.`},
{t:"num",q:md`What is the entropy of a fair six-sided die, in bits? (3 decimal places)`,a:2.58496,tol:5e-4,why:md`$\log_26\approx2.585$ bits.`},
{t:"proof",q:md`Let $X$ take at most $K$ values. Prove that $H(X)\le\log K$, with equality if and only if $X$ is uniform on $K$ values.`,sol:md`Let $p$ be the distribution of $X$ and $S$ its support, with $|S|\le K$. Then
$$H(X) = \sum_{x\in S}p(x)\log\frac1{p(x)} = \mathbb E\Big[\log\frac1{p(X)}\Big]\le\log\mathbb E\Big[\frac1{p(X)}\Big] = \log\sum_{x\in S}p(x)\frac1{p(x)} = \log|S|\le\log K,$$
where the inequality is Jensen's, since $\log$ is concave. Equality in Jensen requires $1/p(X)$ to be constant on $S$, so $p$ is uniform on $S$, and equality in the last step requires $|S| = K$. Hence equality holds exactly when $X$ is uniform on $K$ values. ∎`}
],
'''+lab("Lab: entropy, mutual information and estimation bias",r'''All quantities are in **bits**. Joint distributions are 2-D arrays \`P[x, y]\`, with rows indexing $X$ and columns indexing $Y$.

1. \`entropy(p)\`: the entropy of any array of probabilities (flatten it first), with $0\log0 = 0$.
2. \`cond_entropy(P)\`: $H(Y\mid X)$, using the chain rule.
3. \`mutual_info(P)\`: $I(X; Y)$.
4. \`plugin_mi(xs, ys)\`: the plug-in estimate of $I(X; Y)$ from paired samples of discrete values (build the empirical joint table with \`np.unique(..., return_inverse=True)\`).

The tests check the Cover and Thomas example (section 2.2), several identities on random tables, and the size of the plug-in estimator's bias on 50 samples versus 200,000.''',"info1_sol.py","info1_test.py")+r'''},''')
mods.append(r'''{id:"info2",title:"Source coding: Kraft, Huffman, and tokenisation",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 5 (sections 5.1–5.9) and section 13.3 (arithmetic coding)",CT,True,"Kraft and McMillan, optimal codes, Huffman's algorithm and its optimality proof. Do problems 5.4 and 5.12."),
rd(180,"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 5–6 (symbol codes, stream codes)",MK,True,"Arithmetic coding explained as well as it ever has been."),
rd(60,"Sennrich, Haddow and Birch, Neural Machine Translation of Rare Words with Subword Units (2016)","https://arxiv.org/abs/1508.07909",True,"The paper that brought byte-pair encoding to neural language processing."),
rd(60,"Delétang et al., Language Modeling Is Compression (2023)","https://arxiv.org/abs/2309.10668",False,"Large language models used as arithmetic-coding compressors for text, images and audio.")])+r'''],
ex:[
{t:"num",q:md`What is the expected codeword length of a Huffman code for probabilities $(0.4, 0.3, 0.2, 0.1)$?`,a:1.9,tol:1e-9,why:md`Merge $0.1 + 0.2 = 0.3$, then $0.3 + 0.3 = 0.6$, then $0.6 + 0.4$. The lengths are $(1, 2, 3, 3)$, so $L = 0.4 + 0.6 + 0.6 + 0.3 = 1.9$ bits, against an entropy of about 1.846.`},
{t:"mc",q:md`Is there a binary prefix code with codeword lengths $(1, 2, 2, 3)$?`,o:[md`No: $\tfrac12 + \tfrac14 + \tfrac14 + \tfrac18 > 1$ violates Kraft's inequality`,md`Yes: any lengths of at least 1 can be achieved`,md`Yes, but only if the code is not uniquely decodable`,md`It depends on the symbol probabilities`],a:0,why:md`The Kraft sum is $1.125 > 1$. By McMillan's theorem, no uniquely decodable code has these lengths either.`},
{t:"num",q:md`In a Shannon code, what is the length of the codeword for a symbol of probability $0.1$?`,a:4,tol:0,why:md`$\lceil-\log_20.1\rceil = \lceil3.32\rceil = 4$.`},
{t:"num",q:md`What is the entropy, in bits, of a source emitting one symbol with probability $0.99$ and another with probability $0.01$? (3 decimal places)`,a:0.080793,tol:5e-4,why:md`$h(0.01)\approx0.0808$ bits. A symbol-by-symbol code still needs 1 bit per symbol, which is why arithmetic coding or block coding is used for skewed sources.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The expected length of any uniquely decodable code is at least the entropy of the source","Huffman coding is optimal among symbol-by-symbol prefix codes","Byte-pair encoding was originally invented as a data compression algorithm","Perplexities of two language models with different tokenisers are directly comparable","Arithmetic coding can use a probability model that changes as it reads the message"],a:[0,1,2,4],why:md`Different tokenisers split the same text into different numbers of tokens, so per-token perplexities are not comparable; convert to bits per byte.`},
{t:"proof",q:md`Prove that the codeword lengths $\ell_1, \ldots, \ell_K$ of any binary prefix code satisfy $\sum_i2^{-\ell_i}\le1$.`,sol:md`Let $\ell_{\max} = \max_i\ell_i$ and consider the complete binary tree of depth $\ell_{\max}$. Each codeword is a node at depth $\ell_i$, and it has $2^{\ell_{\max} - \ell_i}$ descendants at depth $\ell_{\max}$ (counting itself if $\ell_i = \ell_{\max}$). Because no codeword is a prefix of another, no codeword is an ancestor of another, so these sets of descendants are disjoint. There are only $2^{\ell_{\max}}$ nodes at depth $\ell_{\max}$, so
$$\sum_i2^{\ell_{\max} - \ell_i}\le2^{\ell_{\max}}.$$
Dividing by $2^{\ell_{\max}}$ gives $\sum_i2^{-\ell_i}\le1$. ∎`}
],
'''+lab("Lab: Huffman coding and byte-pair encoding",r'''1. \`huffman(freqs)\`: \`freqs\` maps symbols to positive weights. Return a dict mapping each symbol to its codeword, a string of \`"0"\` and \`"1"\`. Use \`heapq\`, and give a single-symbol source the codeword \`"0"\`.
2. \`decode(bits, code)\`: decode a string of bits into the list of symbols.
3. \`bpe_train(word_counts, num_merges)\`: \`word_counts\` maps words to frequencies. Represent each word as a tuple of its characters followed by \`"</w>"\`. At each step, count adjacent pairs weighted by word frequency, merge the most frequent pair everywhere (**break ties by choosing the smallest pair in Python's tuple ordering**), and record it. Return the list of merges as \`(a, b)\` tuples.
4. \`bpe_apply(word, merges)\`: tokenise one word by applying the merges in order, returning a list of tokens.

The tests check Huffman's optimality against every possible set of prefix-code lengths on small alphabets, and reproduce the first merges of Sennrich et al.'s example.''',"info2_sol.py","info2_test.py",pkgs=())+r'''},''')
mods.append(r'''{id:"info3",title:"KL divergence, cross-entropy and perplexity",
brief:md`x`,
read:[
'''+',\n'.join([
rd(120,"Cover and Thomas, Elements of Information Theory, 2nd ed., sections 2.3, 2.6 and 11.1–11.3 (relative entropy, the method of types)",CT,True),
rd(120,"Jurafsky and Martin, Speech and Language Processing, 3rd ed. draft, ch. 3 (n-gram language models, perplexity, smoothing)","https://web.stanford.edu/~jurafsky/slp3/",True),
rd(90,"Bishop, Pattern Recognition and Machine Learning, section 1.6 and section 10.1 (relative entropy, variational inference)","https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/",True,"Includes the figure contrasting forward and reverse KL fits to a bimodal distribution."),
rd(60,"Müller, Kornblith and Hinton, When Does Label Smoothing Help? (2019)","https://arxiv.org/abs/1906.02629",False)])+r'''],
ex:[
{t:"num",q:md`Compute $D_{\mathrm{KL}}(p\,\|\,q)$ in bits for $p = (\tfrac34, \tfrac14)$ and $q = (\tfrac12, \tfrac12)$. (4 decimal places)`,a:0.188722,tol:2e-4,why:md`$D(p\,\|\,\text{uniform}) = \log_22 - H(p) = 1 - h(0.25)\approx1 - 0.8113 = 0.1887$.`},
{t:"num",q:md`A language model assigns uniform probability over a vocabulary of 50,000 tokens. What is its perplexity?`,a:50000,tol:1e-9,why:md`Its cross-entropy is $\log 50000$ in any base, and exponentiating in the same base gives 50,000: a uniform model's perplexity is its vocabulary size.`},
{t:"num",q:md`A model's held-out loss is 2.0 nats per token. What is its perplexity? (2 decimal places)`,a:7.389056,tol:1e-3,why:md`$e^{2}\approx7.39$.`},
{t:"mc",q:md`A single Gaussian $q$ is fitted to a mixture $p$ of two well-separated Gaussians by minimising $D_{\mathrm{KL}}(p\,\|\,q)$. What does the fit look like?`,o:["Centred between the modes, with a variance wide enough to cover both","Locked onto one of the modes, with that mode's variance","Exactly equal to p","Centred on the larger mode with zero variance"],a:0,why:md`Forward KL heavily penalises $q\approx0$ where $p > 0$, so $q$ must cover all of $p$'s mass. It is mass-covering, as in maximum likelihood.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Maximum likelihood minimises the KL divergence from the empirical distribution to the model","KL divergence is symmetric","The cross-entropy H(p, q) is at least the entropy H(p)","If q assigns zero probability to an outcome that p gives positive probability, then the KL divergence from p to q is infinite","A perplexity of 1 means the model is uniformly uncertain"],a:[0,2,3],why:md`KL is asymmetric. A perplexity of 1 means the model is certain and right every time; a uniform model has perplexity equal to the vocabulary size.`},
{t:"proof",q:md`Prove Gibbs' inequality: for distributions $p$ and $q$ on a finite set, $D_{\mathrm{KL}}(p\,\|\,q)\ge0$, with equality if and only if $p = q$. (You may use Jensen's inequality.)`,sol:md`Let $S = \{x : p(x) > 0\}$. If $q(x) = 0$ for some $x\in S$ the divergence is $+\infty$ and there is nothing to prove, so assume $q > 0$ on $S$. Since $-\log$ is strictly convex, Jensen's inequality gives
$$D_{\mathrm{KL}}(p\,\|\,q) = \sum_{x\in S}p(x)\Big(-\log\frac{q(x)}{p(x)}\Big)\ge-\log\sum_{x\in S}p(x)\frac{q(x)}{p(x)} = -\log\sum_{x\in S}q(x)\ge-\log1 = 0.$$
For equality, both inequalities must be tight. Strict convexity makes the first tight only if $q(x)/p(x)$ equals a constant $c$ on $S$, and the second only if $\sum_{x\in S}q(x) = 1$. Then $c = \sum_Sq/\sum_Sp = 1$, so $q = p$ on $S$, and $q$ is zero off $S$, so $q = p$. Conversely, $p = q$ gives zero. ∎`}
],
'''+lab("Lab: KL, perplexity, and mode-seeking versus mass-covering",r'''All information quantities are in **bits**.

1. \`kl(p, q)\` and \`cross_entropy(p, q)\` for probability vectors. Terms with $p = 0$ contribute nothing. Return \`float("inf")\` if $q = 0$ anywhere $p > 0$.
2. \`bigram_ppl(train, test, k)\`: build a character bigram model from the string \`train\` with add-\`k\` smoothing over the vocabulary of every character in \`train\` or \`test\`, and return its perplexity $2^{-\frac1{n-1}\sum_t\log_2q(c_t\mid c_{t-1})}$ on \`test\`, averaging over the $n - 1$ transitions.
3. \`fit_gaussian(x, p, direction)\`: \`x\` is a grid and \`p\` a probability vector on it. Over every $\mu$ in \`np.linspace(-4, 4, 161)\` and $\sigma$ in \`np.linspace(0.2, 4, 77)\`, form the Gaussian on the grid, normalised to sum to 1, and return the \`(mu, sigma)\` minimising \`kl(p, q)\` when \`direction == "forward"\` or \`kl(q, p)\` when it is \`"reverse"\`.''',"info3_sol.py","info3_test.py")+r'''},''')
mods.append(r'''{id:"info4",title:"Channels, capacity, data processing and Fano",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Cover and Thomas, Elements of Information Theory, 2nd ed., sections 2.8 and 2.10 and ch. 7 (sections 7.1–7.7)",CT,True,"The data-processing inequality, Fano's inequality, channel capacity and the proof of the channel coding theorem. Do problems 7.1 and 7.8."),
rd(180,"David MacKay, Information Theory, Inference, and Learning Algorithms, ch. 9–10 (communication over a noisy channel)",MK,True),
rd(120,"Polyanskiy and Wu, Information Theory: From Coding to Learning, ch. 3 and ch. 31 (data processing, Fano, minimax lower bounds), free draft",PW,False,"A modern treatment that connects information theory directly to statistical lower bounds."),
rd(60,"Saxe et al., On the Information Bottleneck Theory of Deep Learning (2018)","https://openreview.net/forum?id=ry_WPG-A-",False,"A careful critique of information-plane claims about deep networks.")])+r'''],
ex:[
{t:"num",q:md`What is the capacity of a binary erasure channel with erasure probability $0.25$, in bits per use?`,a:0.75,tol:1e-9,why:md`$C = 1 - e = 0.75$.`},
{t:"num",q:md`What is the capacity of a binary symmetric channel with crossover probability $0.05$? (4 decimal places)`,a:0.713603,tol:2e-4,why:md`$1 - h(0.05)\approx1 - 0.2864 = 0.7136$ bits per use.`},
{t:"num",q:md`A 5-class problem has $H(X\mid Y) = 1.5$ bits. Using the weakened form of Fano's inequality, $P_e\ge\frac{H(X\mid Y) - 1}{\log_2(K-1)}$, what is the lower bound on the error of any classifier?`,a:0.25,tol:1e-9,why:md`$(1.5 - 1)/\log_24 = 0.5/2 = 0.25$.`},
{t:"mc",q:md`Features $Z$ are computed from an image $X$ by a fixed neural network, and the label is $Y$. Which inequality must hold?`,o:[md`$I(Y; Z)\le I(Y; X)$`,md`$I(Y; Z)\ge I(Y; X)$`,md`$H(Z)\le H(Y)$`,md`$I(X; Z)\le I(Y; Z)$`],a:0,why:md`$Y\to X\to Z$ is a Markov chain because $Z$ depends on $Y$ only through $X$. The data-processing inequality gives $I(Y; Z)\le I(Y; X)$: features cannot know more about the label than the image does.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Below capacity, the error probability can be made arbitrarily small by coding over long blocks","A binary symmetric channel with crossover probability 0.5 has capacity 0","The capacity-achieving input distribution is always uniform","Erasures at rate e cost less capacity than bit flips at rate e, for 0 < e < 1/2","Shannon's achievability proof constructs an explicit, efficiently decodable code"],a:[0,1,3],why:md`The Z-channel's optimal input is not uniform. Shannon's proof uses random codebooks; efficient near-capacity codes came decades later. $1 - e > 1 - h(e)$ because $h(e) > e$ on $(0, \tfrac12)$.`},
{t:"proof",q:md`Let $X\to Y\to Z$ be a Markov chain. Prove the data-processing inequality $I(X; Z)\le I(X; Y)$. You may use the chain rule $I(X; Y, Z) = I(X; Y) + I(X; Z\mid Y)$ and the non-negativity of conditional mutual information.`,sol:md`Apply the chain rule for mutual information in both orders:
$$I(X; Y, Z) = I(X; Z) + I(X; Y\mid Z) = I(X; Y) + I(X; Z\mid Y).$$
The Markov property says that $X$ and $Z$ are conditionally independent given $Y$, so $I(X; Z\mid Y) = 0$. Hence $I(X; Z) + I(X; Y\mid Z) = I(X; Y)$, and since $I(X; Y\mid Z)\ge0$, we get $I(X; Z)\le I(X; Y)$. Equality holds if and only if $I(X; Y\mid Z) = 0$, that is, when $X\to Z\to Y$ is also a Markov chain ($Z$ is sufficient for $X$'s information in $Y$). ∎`}
],
'''+lab("Lab: Blahut–Arimoto, data processing and Fano",r'''Channels are row-stochastic matrices \`W[x, y]\` $= W(y\mid x)$. All quantities are in **bits**.

1. \`h2(p)\`: the binary entropy function, with $h(0) = h(1) = 0$.
2. \`channel_mi(px, W)\`: $I(X; Y)$ for input distribution \`px\` through channel \`W\`.
3. \`blahut_arimoto(W, iters=2000, tol=1e-12)\`: the iteration from the briefing, starting from a uniform input. Return \`(capacity, px)\`.
4. \`fano_min_error(h, K)\`: the smallest $P_e\in[0, (K-1)/K]$ with $h_2(P_e) + P_e\log_2(K - 1)\ge h$, found by bisection.

The tests check the capacities of the binary symmetric, erasure and Z-channels, the data-processing inequality on random chains of channels, and Fano's bound.''',"info4_sol.py","info4_test.py")+r'''},''')
mods.append(r'''{id:"info5",title:"Maximum entropy, exponential families and contrastive learning",
brief:md`x`,
read:[
'''+',\n'.join([
rd(180,"Cover and Thomas, Elements of Information Theory, 2nd ed., ch. 12 (maximum entropy)",CT,True),
rd(120,"Wainwright and Jordan, Graphical Models, Exponential Families, and Variational Inference, ch. 3 (exponential families)","https://people.eecs.berkeley.edu/~wainwrig/Papers/WaiJor08_FTML.pdf",True,"Convexity of the log-partition function, mean parameters and the conjugate duality between them."),
rd(60,"van den Oord, Li and Vinyals, Representation Learning with Contrastive Predictive Coding (2018)","https://arxiv.org/abs/1807.03748",True,"The InfoNCE loss and its mutual-information bound."),
rd(90,"Poole et al., On Variational Bounds of Mutual Information (2019)","https://arxiv.org/abs/1905.06922",False),
rd(90,"Jaynes, Information Theory and Statistical Mechanics (1957)","https://doi.org/10.1103/PhysRev.106.620",False,"The paper that introduced the maximum-entropy principle as a rule of inference.")])+r'''],
ex:[
{t:"mc",q:md`Among all distributions on $\mathbb R$ with a given mean and variance, which has maximum entropy?`,o:["The Gaussian","The uniform distribution on an interval","The Laplace distribution","The Cauchy distribution"],a:0,why:md`Fixing $\mathbb E[X]$ and $\mathbb E[X^2]$ makes the maximum-entropy density proportional to $\exp(\lambda_1x + \lambda_2x^2)$, a Gaussian. The Cauchy distribution has no finite variance.`},
{t:"num",q:md`The maximum-entropy density on $x\ge0$ with mean 2 is exponential. What is its differential entropy in nats? (3 decimal places)`,a:1.693147,tol:5e-4,why:md`An exponential with mean $\mu$ has entropy $1 + \ln\mu = 1 + \ln2\approx1.693$ nats.`},
{t:"num",q:md`What is the largest mutual information, in nats, that the InfoNCE bound can certify with a batch of $N = 1024$? (3 decimal places)`,a:6.931472,tol:5e-4,why:md`The loss is non-negative, so the bound $\log N - \mathcal L$ is at most $\ln1024\approx6.931$ nats.`},
{t:"num",q:md`Logits $(0, \ln3)$ and true class 1 (the first). What is the derivative of the cross-entropy loss with respect to the first logit?`,a:-0.75,tol:1e-9,why:md`The softmax is $(\tfrac14, \tfrac34)$, and the gradient is softmax minus one-hot: $\tfrac14 - 1 = -0.75$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The log-partition function of an exponential family is convex in the natural parameters","Maximum-likelihood estimation in an exponential family matches the model's expected sufficient statistics to their empirical averages","With no constraints beyond normalisation, the maximum-entropy distribution on K values is uniform","The InfoNCE bound can exceed log N if the critic is good enough","Multinomial logistic regression is an exponential-family model"],a:[0,1,2,4],why:md`The InfoNCE loss is a cross-entropy and so is non-negative, which caps the bound at $\log N$.`},
{t:"proof",q:md`Let $p(x) = \exp\big(\sum_j\lambda_jf_j(x)\big)/Z$ on a finite set, and let $q$ be any distribution with $\mathbb E_q[f_j] = \mathbb E_p[f_j]$ for every $j$. Prove that $H(q)\le H(p)$, with equality if and only if $q = p$.`,sol:md`Since $\log p(x) = \sum_j\lambda_jf_j(x) - \log Z$ is a linear combination of the $f_j$ plus a constant, and $q$ and $p$ have the same expectations of every $f_j$,
$$\mathbb E_q[\log p(X)] = \sum_j\lambda_j\mathbb E_q[f_j] - \log Z = \sum_j\lambda_j\mathbb E_p[f_j] - \log Z = \mathbb E_p[\log p(X)] = -H(p).$$
Therefore
$$H(p) - H(q) = -\mathbb E_q[\log p(X)] + \mathbb E_q[\log q(X)] = \mathbb E_q\Big[\log\frac{q(X)}{p(X)}\Big] = D_{\mathrm{KL}}(q\,\|\,p)\ge0,$$
by Gibbs' inequality, with equality if and only if $q = p$. (Note that $p > 0$ everywhere, so the divergence is finite.) ∎`}
],
'''+lab("Lab: maximum entropy and the InfoNCE bound",r'''1. \`maxent_die(mean, faces=6)\`: the maximum-entropy distribution on $\{1, \ldots, \text{faces}\}$ with the given mean. Its form is $p_k\propto e^{\lambda k}$; find $\lambda$ by bisection (the mean is increasing in $\lambda$), and compute the exponentials stably by subtracting the largest exponent.
2. \`infonce(S)\`: \`S\` is an $N\times N$ matrix of critic scores, with \`S[i, j]\` $= f(x_i, y_j)$ and the true pairs on the diagonal. Return the mean InfoNCE loss in **nats**. It must be stable for scores in the thousands, so write a log-sum-exp.
3. \`mi_lower_bound(S)\`: $\log N - \mathcal L$.

The tests reproduce Jaynes's dice, check that no other distribution with mean 4.5 has higher entropy, compare the bound with the exact mutual information of correlated Gaussians, and show that it can never exceed $\log N$.''',"info5_sol.py","info5_test.py",hide=("logsumexp",))+r'''}''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`$X$ is uniform on $\{1, 2, 3, 4\}$ and $Y = X$. What is $I(X; Y)$ in bits?`,a:2,tol:1e-9,why:md`$I(X; X) = H(X) = \log_24 = 2$ bits.`},
{t:"num",q:md`What is the expected length of a Huffman code for probabilities $(0.5, 0.2, 0.2, 0.1)$?`,a:1.8,tol:1e-9,why:md`Merge $0.1 + 0.2$, then $0.3 + 0.2$, then $0.5 + 0.5$. The lengths are $(1, 2, 3, 3)$ and $L = 0.5 + 0.4 + 0.6 + 0.3 = 1.8$ bits.`},
{t:"num",q:md`What is the capacity of a binary symmetric channel with crossover probability $0.11$? (2 decimal places)`,a:0.5,tol:5e-3,why:md`$1 - h(0.11)\approx1 - 0.5 = 0.5$ bits per use.`},
{t:"num",q:md`A model has cross-entropy 5 bits per token on held-out text. What is its perplexity?`,a:32,tol:1e-9,why:md`$2^5 = 32$.`},
{t:"mc",q:md`In RLHF, the policy $\pi$ is penalised by a KL term relative to a reference model $\pi_{\text{ref}}$. Which direction is it, and what behaviour does it encourage?`,o:[md`$D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which is mode-seeking: $\pi$ may concentrate on some of $\pi_{\text{ref}}$'s behaviours`,md`$D_{\mathrm{KL}}(\pi_{\text{ref}}\,\|\,\pi)$, which is mode-seeking`,md`$D_{\mathrm{KL}}(\pi\,\|\,\pi_{\text{ref}})$, which forces $\pi$ to cover every behaviour of $\pi_{\text{ref}}$`,"It is symmetric, so the direction does not matter"],a:0,why:md`The penalty is an expectation under the policy's own samples, $\mathbb E_\pi[\log\pi - \log\pi_{\text{ref}}]$: a reverse KL from the policy's point of view, which allows dropping modes of the reference.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`$I(X; Y) = D_{\mathrm{KL}}\big(p(x, y)\,\|\,p(x)p(y)\big)$`,"Fano's inequality lower-bounds the error of every estimator of X from Y","The plug-in estimator of mutual information is unbiased","Byte-pair encoding guarantees that every word in the training corpus becomes a single token","Processing data with a deterministic function can decrease, but never increase, the information it carries about another variable"],a:[0,1,4],why:md`The plug-in estimator is biased upwards. BPE merges only the most frequent pairs until the vocabulary budget runs out, so rare words stay split.`},
{t:"num",q:md`Compute $D_{\mathrm{KL}}\big(\mathrm{Bern}(0.5)\,\|\,\mathrm{Bern}(0.25)\big)$ in bits. (4 decimal places)`,a:0.207519,tol:2e-4,why:md`$0.5\log_2\frac{0.5}{0.25} + 0.5\log_2\frac{0.5}{0.75} = 0.5 - 0.5\log_21.5\approx0.5 - 0.2925 = 0.2075$.`},
{t:"proof",q:md`Show that $I(X; Y) = D_{\mathrm{KL}}\big(p_{XY}\,\|\,p_Xp_Y\big)$, where $I(X; Y) = H(X) - H(X\mid Y)$. Deduce that $I(X; Y)\ge0$, with equality if and only if $X$ and $Y$ are independent.`,sol:md`Write both entropies as expectations over the joint distribution:
$$H(X) - H(X\mid Y) = \mathbb E\big[-\log p(X)\big] - \mathbb E\big[-\log p(X\mid Y)\big] = \mathbb E\Big[\log\frac{p(X\mid Y)}{p(X)}\Big] = \mathbb E\Big[\log\frac{p(X, Y)}{p(X)p(Y)}\Big],$$
using $p(x\mid y) = p(x, y)/p(y)$. The last expression is $\sum_{x,y}p(x, y)\log\frac{p(x, y)}{p(x)p(y)} = D_{\mathrm{KL}}(p_{XY}\,\|\,p_Xp_Y)$. (Note that $p(x)p(y) > 0$ wherever $p(x, y) > 0$, so the divergence is finite.)

By Gibbs' inequality this is non-negative, and it is zero if and only if $p(x, y) = p(x)p(y)$ for all $x, y$, which is the definition of independence. ∎`}
]},'''
project=r'''project:{hours:12,title:"Compression is prediction: build a neural compressor",
brief:md`Build a working lossless compressor whose probability model is a language model, and measure how its compression ratio tracks its cross-entropy.

**Data.** At least 10 MB of English text (for example, the enwik8 benchmark, the first $10^8$ bytes of Wikipedia, or a slice of it).

**Requirements**

1. **Arithmetic coder.** Implement an arithmetic coder (or the closely related range coder or rANS) with integer arithmetic, and verify that decode(encode(x)) = x exactly on every test file.
2. **Models.** Drive the coder with at least three byte-level models of increasing strength: an order-0 frequency model, an adaptive order-$k$ context model with smoothing (try $k$ = 2, 3, 4), and a small neural model (an LSTM or a tiny transformer, trained on a separate split). The model must be causal: the decoder must be able to recompute every probability.
3. **Measure.** For each model, report the compressed size in bits per byte on held-out text, and the model's cross-entropy in bits per byte computed directly from its log-probabilities. Show that the two agree to within a small overhead, and explain the overhead.
4. **Baselines.** Compare with gzip, bzip2 and xz on the same files, and explain why your best model does or does not beat them.
5. **Cost.** Report compression and decompression speed. Discuss the trade-off between model size and compressed size, including the bits you would need to transmit the model itself (minimum description length).
6. **Tokenisation (optional).** Repeat with a BPE tokeniser from module 2 in front of the neural model, and explain how you convert its per-token loss back to bits per byte.

**Write-up (three pages):** the coder's design and correctness checks, a table of bits per byte for every model and baseline, a plot of compressed size against model cross-entropy, and a discussion of what this says about the claim that language modelling is compression.`,
rubric:["Arithmetic coder round-trips exactly on every file","At least three causal models of increasing strength","Compressed size matches model cross-entropy, with the overhead explained","Fair comparison with gzip, bzip2 and xz","Speed and model-size costs reported, with an MDL discussion","Write-up connects results to the compression–prediction equivalence"]}
});'''
head=r'''DE.course({
id:"info",code:"DE 204",zone:2,order:4,title:"Information Theory",
tagline:"Entropy, coding and compression, KL divergence and cross-entropy, channels and their limits, maximum entropy and contrastive learning.",
modeled:[["MIT 6.441 Information Theory","https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/"],["Cambridge Information Theory, Pattern Recognition and Neural Networks (David MacKay)","https://www.inference.org.uk/itila/book.html"]],
texts:[["Cover and Thomas, Elements of Information Theory, 2nd ed. (Wiley)","https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X"],["David MacKay, Information Theory, Inference, and Learning Algorithms (free)","https://www.inference.org.uk/itila/book.html"],["Polyanskiy and Wu, Information Theory: From Coding to Learning (free draft)","https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf"]],
prereq:["prob"],
intro:md`Every language model is trained to minimise a cross-entropy, evaluated by its perplexity, and, in a precise sense, is a compressor. Information theory is the mathematics behind those words. This course builds it from Shannon's definitions: entropy and mutual information, the limits of lossless compression and the codes that reach them, KL divergence and why maximum likelihood minimises it, the capacity of noisy channels and the inequalities that limit what any learner can know, and the maximum-entropy principle that produces exponential families, the softmax and the contrastive losses behind CLIP.

It follows Cover and Thomas and MacKay, with every topic tied to machine learning: decision-tree splits, tokenisers, perplexity, label smoothing, forward and reverse KL in variational inference and RLHF, the information bottleneck debate, and InfoNCE.

**Format.** Five modules, each with a lab: entropy and estimation bias, Huffman coding and byte-pair encoding, KL and perplexity, channel capacity by Blahut–Arimoto, and maximum entropy with the InfoNCE bound.`,
modules:[
'''
src=head+',\n'.join(m.rstrip().rstrip(',') for m in mods)+'\n],\n'+exam+'\n'+project+'\n'
open('/home/user/deepend/content/2-4-info.js','w').write(src)
print(len(src))
