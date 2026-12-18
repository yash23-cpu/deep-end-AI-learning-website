import re
L=lambda f: open('/tmp/optlab/'+f).read().strip('\n')
def starter(sol):
    # keep imports, signatures, docstring-free bodies -> pass
    out=[];lines=sol.split('\n');i=0
    while i<len(lines):
        l=lines[i]
        if l.startswith('def '):
            out.append(l); out.append('    pass'); out.append('')
            i+=1
            while i<len(lines) and (lines[i].startswith(' ') or lines[i]==''): i+=1
            continue
        if l.startswith('import') or l.startswith('from'): out.append(l)
        elif l.strip()=='' and out and out[-1]!='': out.append('')
        i+=1
    return '\n'.join(out).rstrip()+'\n'
def lab(title,prompt,sol,test):
    s=L(sol); t=L(test)
    for x in (prompt,s,t): assert '${' not in x and '`' not in x.replace('\\`','')
    return 'lab:{title:"%s",pkgs:["numpy"],\nprompt:md`%s`,\nstarter:md`%s`,\ntests:md`%s\n`,\nsolution:md`%s\n`}'%(title,prompt,starter(s),t,s)
open('/tmp/gen/starter_check.txt','w').write(starter(L('opt4_sol.py')))

R=lambda *xs: '['+','.join(xs)+']'
def rd(m,t,u,req,note=None):
    s='{min:%d,t:"%s",u:"%s",req:%s'%(m,t,u,'true' if req else 'false')
    if note: s+=',note:"%s"'%note
    return s+'}'
mods=[]
# ---------------- opt1
mods.append(r'''{id:"opt1",title:"Convex sets, convex functions and why convexity matters",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Boyd and Vandenberghe, Convex Optimization, ch. 2 (sections 2.1–2.3) and ch. 3 (sections 3.1–3.2)","https://web.stanford.edu/~boyd/cvxbook/",True,"Convex sets, convex functions, and the operations that preserve convexity. Do exercises 3.1, 3.16 and 3.18."),
rd(240,"Stanford EE364a lectures 1–4 (Boyd, video and slides)","https://web.stanford.edu/class/ee364a/",True),
rd(90,"Bubeck, Convex Optimization: Algorithms and Complexity, ch. 1","https://arxiv.org/abs/1405.4980",False,"A compact, modern introduction aimed at machine learning."),
rd(240,"Nesterov, Lectures on Convex Optimization, 2nd ed., section 2.1 (smooth convex functions)","https://link.springer.com/book/10.1007/978-3-319-91578-4",False,"The definitive treatment of L-smooth and strongly convex function classes.")])+r'''],
ex:[
{t:"multi",q:md`Which functions are convex on the stated domain? Select all that apply.`,o:[md`$e^{x}$ on $\mathbb R$`,md`$\log x$ on $x > 0$`,md`$\max(0, 1 - x)$ on $\mathbb R$`,md`$x^3$ on $\mathbb R$`,md`$\|Ax - b\|_2$ on $\mathbb R^n$`],a:[0,2,4],why:md`$\log$ is concave. $x^3$ has $f'' = 6x < 0$ for $x < 0$. The hinge is a pointwise max of affine functions, and a norm composed with an affine map is convex.`},
{t:"num",q:md`$f(x) = \tfrac12x^\top Ax$ with $A = \begin{pmatrix}3 & 1\\1 & 3\end{pmatrix}$. What is the condition number $\kappa = L/\mu$?`,a:2,tol:1e-9,why:md`The eigenvalues of $A$ are $4$ and $2$, so $L = 4$, $\mu = 2$ and $\kappa = 2$.`},
{t:"mc",q:md`$f$ is convex and differentiable, and $\nabla f(x^\ast) = 0$. What can you conclude?`,o:[md`$x^\ast$ is a global minimiser of $f$`,md`$x^\ast$ is a local minimiser, but perhaps not global`,md`$x^\ast$ may be a saddle point`,md`Nothing without second-order information`],a:0,why:md`The first-order condition gives $f(y)\ge f(x^\ast) + \nabla f(x^\ast)^\top(y - x^\ast) = f(x^\ast)$ for every $y$.`},
{t:"num",q:md`$X$ takes the values 0 and 2 with probability $\tfrac12$ each. Compute the Jensen gap $\mathbb E[e^X] - e^{\mathbb E X}$ to 4 decimal places.`,a:1.4762,tol:2e-4,why:md`$\mathbb E[e^X] = (1 + e^2)/2\approx4.1945$ and $e^{\mathbb EX} = e\approx2.7183$, a gap of about $1.4762 > 0$, as Jensen requires for convex $e^x$.`},
{t:"mc",q:md`A twice-differentiable $f$ is $L$-smooth. Which statement is equivalent?`,o:[md`$\nabla^2 f(x)\preceq LI$ for all $x$ (for convex $f$: all Hessian eigenvalues lie in $[0, L]$)`,md`$\nabla^2 f(x)\succeq LI$ for all $x$`,md`$|f(x)|\le L$ for all $x$`,md`$\|\nabla f(x)\|\le L$ for all $x$`],a:0,why:md`Smoothness bounds the curvature from above: the gradient changes by at most $L$ per unit of distance. Bounding $\|\nabla f\|$ is Lipschitz continuity of $f$ itself, a different condition.`},
{t:"proof",q:md`Let $f:\mathbb R^n\to\mathbb R$ be convex. Prove that every local minimum of $f$ is a global minimum.`,sol:md`Let $x^\ast$ be a local minimum: there is $r > 0$ with $f(x^\ast)\le f(z)$ whenever $\|z - x^\ast\| < r$. Suppose for contradiction that some $y$ has $f(y) < f(x^\ast)$. For $\theta\in(0, 1]$, let $z_\theta = (1-\theta)x^\ast + \theta y$. By convexity,
$$f(z_\theta)\le(1-\theta)f(x^\ast) + \theta f(y) < f(x^\ast).$$
But $\|z_\theta - x^\ast\| = \theta\|y - x^\ast\| < r$ once $\theta$ is small enough, so $z_\theta$ lies in the neighbourhood where $f\ge f(x^\ast)$. That's a contradiction, so no such $y$ exists. ∎`}
]},''')
# ---------------- opt2
mods.append(r'''{id:"opt2",title:"Gradient descent, rates and acceleration",
brief:md`x`,
read:[
'''+',\n'.join([
rd(150,"Boyd and Vandenberghe, Convex Optimization, sections 9.1–9.3 (unconstrained minimisation, descent methods, gradient descent)","https://web.stanford.edu/~boyd/cvxbook/",True),
rd(180,"Bubeck, Convex Optimization: Algorithms and Complexity, sections 3.1–3.2 and 3.6–3.7","https://arxiv.org/abs/1405.4980",True,"Gradient descent for smooth and strongly convex functions, the lower bounds, and Nesterov's method, with complete proofs."),
rd(60,"Gabriel Goh, Why Momentum Really Works, Distill (2017)","https://distill.pub/2017/momentum/",False,"Interactive analysis of momentum on quadratics. Play with every slider."),
rd(240,"Nocedal and Wright, Numerical Optimization, ch. 3 (line search methods)","https://link.springer.com/book/10.1007/978-0-387-40065-5",False)])+r'''],
ex:[
{t:"num",q:md`Gradient descent on a convex quadratic with $L = 10$. What is the supremum of fixed step sizes for which it converges from every starting point?`,a:0.2,tol:1e-9,why:md`Along the top eigenvector, the error is multiplied by $1 - \eta L$ each step, which needs $|1 - \eta L| < 1$, so $\eta < 2/L = 0.2$.`},
{t:"num",q:md`For a quadratic with $\kappa = 100$, what is the per-step contraction factor of gradient descent with the best fixed step $\eta = 2/(L + \mu)$? (4 decimal places)`,a:0.980198,tol:1e-4,why:md`$(\kappa - 1)/(\kappa + 1) = 99/101\approx0.9802$.`},
{t:"num",q:md`Gradient descent with $\eta = 0.01$ on $f(x) = \tfrac12(x_1^2 + 100x_2^2)$ from $x_0 = (1, 1)$. What is $x_1$ after 100 steps? (4 decimal places)`,a:0.366032,tol:1e-4,why:md`Coordinate 1 is multiplied by $1 - 0.01 = 0.99$ each step, so $0.99^{100}\approx0.3660$. Coordinate 2 is zeroed in one step.`},
{t:"mc",q:md`For $\mu$-strongly convex, $L$-smooth $f$, how many iterations does Nesterov's accelerated method need to reach accuracy $\varepsilon$?`,o:[md`$O(\sqrt\kappa\log(1/\varepsilon))$`,md`$O(\kappa\log(1/\varepsilon))$`,md`$O(1/\varepsilon^2)$`,md`$O(\log\kappa\log(1/\varepsilon))$`],a:0,why:md`Acceleration replaces $\kappa$ with $\sqrt\kappa$, and that matches the lower bound for first-order methods.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The descent lemma requires f to be convex","Tuned heavy-ball momentum converges at the accelerated rate on strongly convex quadratics","Nesterov's method decreases f at every iteration",md`No first-order method can beat $\Omega(\sqrt\kappa\log(1/\varepsilon))$ iterations on the worst-case smooth strongly convex function`],a:[1,3],why:md`The descent lemma needs only $L$-smoothness. Nesterov's method is not monotone. The lower bound is the Nemirovski–Yudin–Nesterov result.`},
{t:"proof",q:md`Let $f$ be $L$-smooth, so that $f(y)\le f(x) + \nabla f(x)^\top(y - x) + \frac L2\|y - x\|^2$ for all $x, y$. Prove the descent lemma: $f\big(x - \tfrac1L\nabla f(x)\big)\le f(x) - \frac1{2L}\|\nabla f(x)\|^2$. Then show that gradient descent with $\eta = 1/L$ satisfies $\min_{k<K}\|\nabla f(x_k)\|^2\le\frac{2L(f(x_0) - f^\ast)}{K}$.`,sol:md`Put $y = x - \frac1L\nabla f(x)$, so $y - x = -\frac1L\nabla f(x)$. The smoothness bound gives
$$f(y)\le f(x) - \frac1L\|\nabla f(x)\|^2 + \frac L2\cdot\frac1{L^2}\|\nabla f(x)\|^2 = f(x) - \frac1{2L}\|\nabla f(x)\|^2.$$
For the second claim, apply this at each iterate: $\frac1{2L}\|\nabla f(x_k)\|^2\le f(x_k) - f(x_{k+1})$. Summing over $k = 0..K-1$, the right side telescopes to $f(x_0) - f(x_K)\le f(x_0) - f^\ast$. The minimum of $K$ numbers is at most their average, so $\min_k\|\nabla f(x_k)\|^2\le\frac{2L(f(x_0) - f^\ast)}{K}$. ∎`}
],
'''+lab("Lab: racing gradient descent, heavy ball and Nesterov",r'''Implement, returning **every iterate** including $x_0$ as an array of shape \`(iters + 1, n)\`:

1. \`gd(grad, x0, lr, iters)\`: plain gradient descent.
2. \`heavy_ball(grad, x0, lr, beta, iters)\`: $v \leftarrow \beta v - \eta\nabla f(x)$, then $x \leftarrow x + v$, starting from $v = 0$.
3. \`nesterov(grad, x0, L, mu, iters)\`: the constant-momentum strongly convex version: $x_{k+1} = y_k - \nabla f(y_k)/L$, $y_{k+1} = x_{k+1} + \beta(x_{k+1} - x_k)$ with $\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$ and $y_0 = x_0$.
4. \`logistic(w, X, y)\`: return \`(loss, grad)\` for the mean logistic loss with labels in $\{0, 1\}$. Use \`np.logaddexp\` for stability.

The tests run all three methods on $f(x) = \tfrac12(x_1^2 + 100x_2^2)$ and check the rates from the briefing, then check that step $1/L$ with $L = \|X\|_2^2/(4n)$ decreases the logistic loss monotonically.''',"opt2_sol.py","opt2_test.py")+r'''},''')
# ---------------- opt3
mods.append(r'''{id:"opt3",title:"Duality, KKT conditions and constraints as prices",
brief:md`x`,
read:[
'''+',\n'.join([
rd(300,"Boyd and Vandenberghe, Convex Optimization, ch. 5, sections 5.1–5.5 (duality, optimality conditions)","https://web.stanford.edu/~boyd/cvxbook/",True,"Read 5.5.3 on KKT twice. Do exercises 5.1 and 5.13."),
rd(150,"Stanford EE364a lectures on duality (Boyd, lectures 8–9)","https://web.stanford.edu/class/ee364a/",True),
rd(120,"Christopher Burges, A Tutorial on Support Vector Machines for Pattern Recognition (1998)","https://www.microsoft.com/en-us/research/publication/a-tutorial-on-support-vector-machines-for-pattern-recognition/",False,"The SVM dual and the kernel trick derived from KKT."),
rd(60,"Rafailov et al., Direct Preference Optimization (NeurIPS 2023), sections 4–5","https://arxiv.org/abs/2305.18290",False,"The closed-form KL-regularised policy from this briefing, turned into a training objective.")])+r'''],
ex:[
{t:"num",q:md`Minimise $(x - 3)^2$ subject to $x\le1$. What is the optimal Lagrange multiplier $\lambda^\ast$?`,a:4,tol:1e-9,why:md`$\mathcal L = (x-3)^2 + \lambda(x - 1)$. The constraint is active at $x^\ast = 1$, and stationarity gives $2(1 - 3) + \lambda = 0$, so $\lambda^\ast = 4\ge0$.`},
{t:"num",q:md`Project $v = (1.2, 0.4, -0.5)$ onto the probability simplex. What is the first coordinate of the projection?`,a:0.9,tol:1e-9,why:md`With threshold $\tau = 0.3$ (from $r = 2$: $(1.6 - 1)/2$), the projection is $(0.9, 0.1, 0)$.`},
{t:"mc",q:md`At an optimum satisfying the KKT conditions, an inequality constraint is **not** tight: $f_i(x^\ast) < 0$. What does complementary slackness say?`,o:[md`Its multiplier is zero: $\lambda_i^\ast = 0$`,md`Its multiplier is positive`,md`The problem has no strong duality`,md`The constraint must be removed for the solution to be optimal`],a:0,why:md`$\lambda_i^\ast f_i(x^\ast) = 0$ with $f_i(x^\ast)\ne0$ forces $\lambda_i^\ast = 0$. A slack constraint has zero shadow price.`},
{t:"multi",q:md`Which hold for **every** optimisation problem, convex or not? Select all that apply.`,o:["The dual function is concave","Weak duality: the dual optimum is at most the primal optimum","Strong duality: the gap is zero","The KKT conditions are sufficient for optimality"],a:[0,1],why:md`Concavity of $g$ and weak duality need no assumptions. Strong duality and sufficiency of KKT need convexity plus a constraint qualification such as Slater's.`},
{t:"num",q:md`A reference policy is uniform over two responses with rewards $r = (1, 0)$. With KL coefficient $\beta = 0.5$, what probability does the optimal KL-regularised policy give response 1? (4 decimal places)`,a:0.880797,tol:1e-4,why:md`$\pi^\ast\propto\pi_{\text{ref}}e^{r/\beta} = (0.5e^2, 0.5)$, so $\pi^\ast(1) = e^2/(e^2 + 1)\approx0.8808$.`},
{t:"proof",q:md`For the problem $\min f_0(x)$ subject to $f_i(x)\le0$ and $h_j(x) = 0$, with Lagrangian $\mathcal L(x,\lambda,\nu) = f_0(x) + \sum_i\lambda_if_i(x) + \sum_j\nu_jh_j(x)$ and dual function $g(\lambda,\nu) = \inf_x\mathcal L(x,\lambda,\nu)$, prove weak duality: $g(\lambda,\nu)\le p^\ast$ for every $\lambda\ge0$ and every $\nu$. Prove also that $g$ is concave.`,sol:md`Let $\tilde x$ be any feasible point. Then $f_i(\tilde x)\le0$ and $\lambda_i\ge0$ give $\sum_i\lambda_if_i(\tilde x)\le0$, and $h_j(\tilde x) = 0$ gives $\sum_j\nu_jh_j(\tilde x) = 0$. Hence
$$g(\lambda,\nu) = \inf_x\mathcal L(x,\lambda,\nu)\le\mathcal L(\tilde x,\lambda,\nu)\le f_0(\tilde x).$$
Taking the infimum over feasible $\tilde x$ gives $g(\lambda,\nu)\le p^\ast$.

Concavity: for each fixed $x$, the map $(\lambda,\nu)\mapsto\mathcal L(x,\lambda,\nu)$ is affine. A pointwise infimum of affine functions is concave, because $\inf_x(a_x\theta + b_x)$ satisfies the reverse of the convexity inequality: the infimum of a sum is at least the sum of the infima. No convexity of $f_0$ or $f_i$ was used. ∎`}
],
'''+lab("Lab: projections, KKT certificates and the KL-regularised policy",r'''1. \`project_simplex(v)\`: the Euclidean projection onto $\{x\ge0, \sum_ix_i = 1\}$ by the sort-and-threshold algorithm from the briefing.
2. \`simplex_lsq(A, b, iters=5000)\`: minimise $\tfrac12\|Ax - b\|^2$ over the simplex by projected gradient descent with step $1/\|A\|_2^2$, starting from the uniform point.
3. \`kkt_gap(g, x, tol=1e-9)\`: given the gradient $g$ of the objective at a simplex point $x$, return the largest violation of the KKT conditions. On the support ($x_i > $ tol) all $g_i$ must equal a common value $-\nu$ (estimate it as the negative mean of $g$ on the support). Off the support, $g_i + \nu\ge0$. Return the maximum of $|g_i + \nu|$ on the support and $\max(0, -(g_i + \nu))$ off it.
4. \`kl_regularized_policy(ref, r, beta)\`: the maximiser of $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\text{ref})$ over distributions, computed stably in log space.''',"opt3_sol.py","opt3_test.py")+r'''},''')
# ---------------- opt4
mods.append(r'''{id:"opt4",title:"Stochastic optimisation: SGD, momentum, Adam and AdamW",
brief:md`x`,
read:[
'''+',\n'.join([
rd(240,"Bottou, Curtis and Nocedal, Optimization Methods for Large-Scale Machine Learning, SIAM Review 60(2), 2018, sections 1–4","https://arxiv.org/abs/1606.04838",True,"Why SGD beats batch methods for learning, and its convergence theory with fixed and diminishing steps."),
rd(60,"Kingma and Ba, Adam: A Method for Stochastic Optimization (ICLR 2015)","https://arxiv.org/abs/1412.6980",True,"Read sections 1–3, including the bias-correction derivation."),
rd(45,"Loshchilov and Hutter, Decoupled Weight Decay Regularization (ICLR 2019)","https://arxiv.org/abs/1711.05101",False,"The AdamW paper."),
rd(150,"Goodfellow, Bengio and Courville, Deep Learning, ch. 8 (optimisation for training deep models)","https://www.deeplearningbook.org/contents/optimization.html",False)])+r'''],
ex:[
{t:"num",q:md`Adam with $\eta = 0.003$, default $\beta_1$, $\beta_2$ and negligible $\epsilon$ takes its first step from a nonzero gradient. What is the magnitude of the change in each coordinate?`,a:0.003,tol:1e-9,why:md`After bias correction $\hat m_1 = g_1$ and $\hat v_1 = g_1^2$, so each coordinate moves by $\eta\,|g_1|/|g_1| = \eta$.`},
{t:"num",q:md`The batch size increases from 32 to 512. By what factor does the standard deviation of the minibatch gradient noise change?`,a:0.25,tol:1e-9,why:md`The variance scales as $1/b$, so the standard deviation scales as $\sqrt{32/512} = 1/4$.`},
{t:"mc",q:md`What is the difference between Adam with L2 regularisation and AdamW?`,o:["AdamW applies weight decay directly to the weights, outside the adaptive normalisation; Adam + L2 adds the penalty gradient, which then gets normalised per coordinate","They are identical; AdamW is just a different name","AdamW removes the second-moment estimate","AdamW decays the learning rate instead of the weights"],a:0,why:md`With L2 in the gradient, Adam divides $\lambda w$ by $\sqrt{\hat v}$, so weights with large gradient history are hardly decayed. AdamW shrinks every weight by the same factor $(1 - \eta\lambda)$.`},
{t:"mc",q:md`Which step-size schedule satisfies the Robbins–Monro conditions $\sum_k\eta_k = \infty$ and $\sum_k\eta_k^2 < \infty$?`,o:[md`$\eta_k = 1/k$`,md`$\eta_k = 0.01$ (constant)`,md`$\eta_k = 1/k^2$`,md`$\eta_k = 1/\sqrt k$`],a:0,why:md`$\sum 1/k$ diverges and $\sum 1/k^2$ converges. A constant step fails the second condition, $1/k^2$ fails the first, and $1/\sqrt k$ fails the second.`},
{t:"num",q:md`SGD with momentum $v \leftarrow \beta v + g$ uses $\beta = 0.95$. If the gradient were constant, what multiple of the plain-SGD step would the velocity eventually produce?`,a:20,tol:1e-9,why:md`The fixed point of $v = \beta v + g$ is $v = g/(1-\beta) = 20g$.`},
{t:"proof",q:md`$F(w) = \frac1n\sum_{i=1}^n\ell_i(w)$. A minibatch of $b$ indices $i_1, \ldots, i_b$ is drawn independently and uniformly with replacement, and $g = \frac1b\sum_{j=1}^b\nabla\ell_{i_j}(w)$. Prove that $\mathbb E[g] = \nabla F(w)$ and that $\mathbb E\|g - \nabla F(w)\|^2 = \sigma^2/b$, where $\sigma^2 = \frac1n\sum_i\|\nabla\ell_i(w) - \nabla F(w)\|^2$.`,sol:md`Each term $G_j = \nabla\ell_{i_j}(w)$ has $\mathbb E[G_j] = \frac1n\sum_i\nabla\ell_i(w) = \nabla F(w)$, so by linearity $\mathbb E[g] = \nabla F(w)$.

Let $D_j = G_j - \nabla F(w)$. These are i.i.d. with mean zero and $\mathbb E\|D_j\|^2 = \sigma^2$. Then
$$\mathbb E\|g - \nabla F\|^2 = \frac1{b^2}\,\mathbb E\Big\|\sum_jD_j\Big\|^2 = \frac1{b^2}\Big(\sum_j\mathbb E\|D_j\|^2 + \sum_{j\ne k}\mathbb E[D_j]^\top\mathbb E[D_k]\Big) = \frac{b\sigma^2}{b^2} = \frac{\sigma^2}{b},$$
since the cross terms vanish by independence and zero mean. ∎`}
],
'''+lab("Lab: SGD, momentum, Adam and AdamW from scratch",r'''Each optimiser step takes the current weights \`w\`, a gradient \`g\` and a mutable \`state\` dict (empty on the first call), and returns the new weights.

1. \`momentum_step(w, g, state, lr, beta=0.9)\`: PyTorch-style $v\leftarrow\beta v + g$, $w\leftarrow w - \eta v$.
2. \`adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False)\`: Adam with bias correction. If \`wd > 0\` and not \`decoupled\`, add \`wd * w\` to the gradient (L2). If \`decoupled\`, subtract \`lr * wd * w\` from the weights in addition to the Adam step (AdamW), both computed from the old \`w\`.
3. \`logistic_loss_grad(w, X, y)\` returns \`(loss, grad)\` for the mean logistic loss.
4. \`train_logreg(X, y, method, lr, epochs, batch, rng)\`: minibatch training from \`w = 0\` with \`method\` in \`"sgd"\`, \`"momentum"\`, \`"adam"\`, shuffling with \`rng.permutation\` each epoch. Return \`(w, full_training_loss)\`.

The tests check Adam's first step and scale invariance, the momentum fixed point, the AdamW versus L2 difference, and that all three train a badly scaled logistic regression.''',"opt4_sol.py","opt4_test.py")+r'''},''')
# ---------------- opt5
mods.append(r'''{id:"opt5",title:"Proximal methods, sparsity and the nonconvex landscape",
brief:md`x`,
read:[
'''+',\n'.join([
rd(180,"Parikh and Boyd, Proximal Algorithms, Foundations and Trends in Optimization (2014), ch. 1–4","https://web.stanford.edu/~boyd/papers/prox_algs.html",True,"Proximal operators, their properties, and proximal gradient methods."),
rd(90,"Beck and Teboulle, A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems, SIAM J. Imaging Sciences 2(1), 2009","https://epubs.siam.org/doi/10.1137/080716542",True,"The FISTA paper. Read sections 1–4."),
rd(60,"Cohen et al., Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (ICLR 2021)","https://arxiv.org/abs/2103.00065",False),
rd(60,"Lee, Simchowitz, Jordan and Recht, Gradient Descent Only Converges to Minimizers (COLT 2016)","https://arxiv.org/abs/1602.04915",False)])+r'''],
ex:[
{t:"num",q:md`Compute the soft-thresholding value $S_{0.5}(-1.7)$.`,a:-1.2,tol:1e-9,why:md`$\operatorname{sign}(-1.7)\max(1.7 - 0.5, 0) = -1.2$.`},
{t:"num",q:md`For the lasso $\frac12\|y - Xw\|^2 + \lambda\|w\|_1$ with $X^\top y = (3, -5, 2)$, what is the smallest $\lambda$ for which $w^\ast = 0$?`,a:5,tol:1e-9,why:md`At $w = 0$ the residual is $y$, and the KKT condition for an all-zero solution is $|X_j^\top y|\le\lambda$ for every $j$. So $\lambda\ge\|X^\top y\|_\infty = 5$.`},
{t:"mc",q:md`Why does $\ell_1$ regularisation produce exact zeros while $\ell_2$ regularisation doesn't?`,o:[md`The $\ell_1$ ball has corners on the coordinate axes, and its prox (soft thresholding) maps a whole interval around 0 to exactly 0`,md`$\ell_1$ is not convex`,md`$\ell_1$ penalises large weights more heavily than $\ell_2$`,md`$\ell_2$ regularisation only works with gradient descent`],a:0,why:md`The $\ell_2$ prox is a uniform rescaling $v/(1 + \eta\lambda)$, which is never exactly zero for $v\ne0$.`},
{t:"num",q:md`ISTA's error decays like $C/K$ and FISTA's like $C'/K^2$. To cut the error by a further factor of 10,000, by what factor must FISTA's iteration count grow?`,a:100,tol:1e-9,why:md`$K^2$ must grow by $10^4$, so $K$ grows by $100$. ISTA would need $10^4$ times as many iterations.`},
{t:"mc",q:md`Cohen et al. (2021) observed the "edge of stability" in full-batch gradient descent on neural networks. What is it?`,o:[md`The sharpness $\lambda_{\max}$ of the Hessian rises until it hovers near $2/\eta$, while the loss keeps decreasing non-monotonically`,"Training always diverges for large learning rates","The loss decreases monotonically whenever the step is below 2/L","Gradient descent converges to saddle points"],a:0,why:md`Classical theory treats the curvature as fixed and asks for $\eta < 2/L$. In practice, the dynamics adapt the curvature to the step size.`},
{t:"proof",q:md`Derive the proximal operator of $g(x) = \lambda|x|$ on $\mathbb R$ with step $t > 0$: show that $\arg\min_x\big(\lambda|x| + \frac1{2t}(x - v)^2\big) = \operatorname{sign}(v)\max(|v| - t\lambda, 0)$.`,sol:md`The objective $h(x)$ is strictly convex, so it has a unique minimiser, characterised by $0\in\partial h(x)$, that is, $0\in\lambda\,\partial|x| + \frac1t(x - v)$.

If $x > 0$: $\lambda + (x - v)/t = 0$, so $x = v - t\lambda$, which is consistent iff $v > t\lambda$.

If $x < 0$: $-\lambda + (x - v)/t = 0$, so $x = v + t\lambda$, which is consistent iff $v < -t\lambda$.

If $x = 0$: we need $0\in[-\lambda, \lambda] - v/t$, that is, $|v|\le t\lambda$.

These three cases cover every $v$ exactly once, and together they say $x^\ast = \operatorname{sign}(v)\max(|v| - t\lambda, 0)$. ∎`}
],
'''+lab("Lab: ISTA and FISTA for the lasso",r'''The lasso objective here is $\frac12\|y - Xw\|^2 + \lambda\|w\|_1$ (no $1/n$).

1. \`soft_threshold(x, t)\`: elementwise $\operatorname{sign}(x)\max(|x| - t, 0)$.
2. \`lasso_obj(X, y, w, lam)\`: the objective value.
3. \`ista(X, y, lam, iters)\`: proximal gradient from $w = 0$ with step $1/L$, $L = \|X\|_2^2$. Return \`(w, history)\`, where \`history\` holds the objective at every iterate including the start (length \`iters + 1\`).
4. \`fista(X, y, lam, iters)\`: Beck–Teboulle acceleration with $t_1 = 1$, same return format.

The tests build an ill-conditioned sparse-recovery problem, check that ISTA is monotone, that both methods reach the same optimum, that the solution satisfies the lasso KKT conditions and recovers the true support, and that FISTA is far ahead after 100 iterations.''',"opt5_sol.py","opt5_test.py")+r'''}''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`A smooth convex function has $L = 4$. Gradient descent with the classical step $1/L$ uses what step size?`,a:0.25,tol:1e-9,why:md`$1/L = 0.25$. Steps up to $2/L = 0.5$ still decrease $f$, but $1/L$ maximises the guaranteed decrease.`},
{t:"num",q:md`For $\mu = 1$ and $L = 16$, what is Nesterov's constant momentum coefficient $\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$?`,a:0.6,tol:1e-9,why:md`$\kappa = 16$ and $\sqrt\kappa = 4$, so $\beta = 3/5$.`},
{t:"mc",q:md`What does Slater's condition require for a convex problem with inequality constraints $f_i(x)\le0$?`,o:["Some point satisfies every inequality strictly and every equality exactly","Every feasible point satisfies the inequalities strictly","The objective is strongly convex","The dual problem is unconstrained"],a:0,why:md`A single strictly feasible point guarantees strong duality, and that the dual optimum is attained, for convex problems.`},
{t:"num",q:md`Compute $S_2(5)$, the soft-thresholding of 5 at level 2.`,a:3,tol:1e-9,why:md`$\operatorname{sign}(5)\max(5 - 2, 0) = 3$.`},
{t:"multi",q:md`Which functions are convex on the stated domain? Select all that apply.`,o:[md`$\|x\|_1$ on $\mathbb R^n$`,md`$\log\det X$ on positive-definite matrices`,md`$-\log x$ on $x > 0$`,md`$\sin x$ on $\mathbb R$`],a:[0,2],why:md`$\log\det$ is concave on the positive-definite cone, and $\sin$ is neither convex nor concave.`},
{t:"num",q:md`In Adam with $\beta_2 = 0.999$, by what factor does bias correction scale the raw second-moment estimate $v_1$ at the first step?`,a:1000,tol:1e-9,why:md`$\hat v_1 = v_1/(1 - 0.999) = 1000\,v_1$.`},
{t:"num",q:md`Minimise $x^2$ subject to $x\ge2$. What is the optimal value of the dual problem?`,a:4,tol:1e-9,why:md`$g(\lambda) = \inf_x x^2 + \lambda(2 - x) = 2\lambda - \lambda^2/4$, maximised at $\lambda = 4$ with value $4 = p^\ast$. Strong duality holds by Slater.`},
{t:"proof",q:md`Let $f(x) = \tfrac12x^\top Ax$ with $A\succ0$ having eigenvalues $\mu = \lambda_1\le\cdots\le\lambda_n = L$. Show that gradient descent with fixed step $\eta$ gives $x_k = (I - \eta A)^kx_0$, that $\|x_k\|\le\rho^k\|x_0\|$ with $\rho = \max_i|1 - \eta\lambda_i|$, and that the choice $\eta = 2/(L + \mu)$ minimises $\rho$, giving $\rho = \frac{\kappa - 1}{\kappa + 1}$.`,sol:md`$\nabla f(x) = Ax$, so $x_{k+1} = x_k - \eta Ax_k = (I - \eta A)x_k$, and by induction $x_k = (I - \eta A)^kx_0$.

$I - \eta A$ is symmetric with eigenvalues $1 - \eta\lambda_i$, so its spectral norm is $\rho = \max_i|1 - \eta\lambda_i|$ and $\|x_k\|\le\rho^k\|x_0\|$.

The function $\lambda\mapsto|1 - \eta\lambda|$ is convex in $\lambda$, so its maximum over $[\mu, L]$ is attained at an endpoint: $\rho(\eta) = \max(|1 - \eta\mu|, |1 - \eta L|)$. The first term decreases in $\eta$ (for $\eta\le1/\mu$) and the second increases (for $\eta\ge1/L$), so the minimum over $\eta$ is where they are equal: $1 - \eta\mu = \eta L - 1$, giving $\eta = 2/(L + \mu)$. Then
$$\rho = 1 - \frac{2\mu}{L + \mu} = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1}.$$ ∎`}
]},'''
project=r'''project:{hours:12,title:"An optimiser bake-off on a real network",
brief:md`Run a careful empirical comparison of optimisers on a small but real deep-learning task, and connect what you see to the theory in this course.

**Task.** Train a small convolutional network or MLP on Fashion-MNIST (or CIFAR-10 if you have a GPU), in PyTorch or JAX.

**Requirements**

1. Compare SGD, SGD with momentum (0.9), Adam and AdamW. For **each** optimiser, sweep the learning rate on a log grid (at least seven values spanning three orders of magnitude) and report the best. An untuned baseline is not a baseline.
2. Use the same budget of steps for every method, with linear warmup followed by cosine decay. Run one ablation without warmup for Adam at its best learning rate, and report what happens.
3. Run every final configuration with at least three seeds, and report test accuracy as mean ± standard deviation, with a bootstrap interval for the best-versus-second-best difference (DE 201).
4. Compare Adam + L2 against AdamW at matched regularisation strength across three strengths, and explain the difference using the briefing for module 4.
5. Track an estimate of the sharpness $\lambda_{\max}$ of the training-loss Hessian (power iteration on Hessian–vector products, DE 102 and DE 103) every few hundred steps for full-batch or large-batch gradient descent at two learning rates. Plot it against $2/\eta$ and say whether you see edge-of-stability behaviour.
6. Plot training loss against steps on a log scale for all methods, and loss against learning rate (the sweep) for each.

**Write-up (three pages):** methods, a results table with uncertainty, the plots, and a discussion of which observations the course's theory predicts, which it doesn't, and why.`,
rubric:["Every optimiser given a fair learning-rate sweep on a log grid","Warmup and cosine schedule used, with a no-warmup ablation","At least three seeds per final configuration, with intervals","Adam + L2 versus AdamW compared at matched strengths and explained","Sharpness tracked with Hessian–vector products and compared with 2/η","Write-up separates what theory predicts from what it doesn't"]}
});'''
src=open('/tmp/gen/opt_head.js').read()+',\n'.join(m.rstrip().rstrip(',') for m in mods)+'\n],\n'+exam+'\n'+project+'\n'
open('/home/user/deepend/content/2-2-opt.js','w').write(src)
print(len(src))
