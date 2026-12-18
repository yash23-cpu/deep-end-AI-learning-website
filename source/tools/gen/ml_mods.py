import sys; sys.path.insert(0,'/tmp/gen')
from common import *
LABDIR[0]='/tmp/mllab'
CS229="https://cs229.stanford.edu/main_notes.pdf"
ESL="https://hastie.su.domains/ElemStatLearn/"
ISL="https://www.statlearning.com/"
PRML="https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/"
UML="https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"
PML="https://probml.github.io/pml-book/book1.html"
mods=[]
mods.append(r'''{id:"ml1",title:"Supervised learning, least squares and regularisation",
brief:md`x`,
'''+reads(
rd(180,"Stanford CS229 lecture notes, ch. 1 (linear regression, the normal equations, the probabilistic interpretation)",CS229,True),
rd(240,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 2 and sections 3.1–3.4 (overview of supervised learning; linear methods, ridge and lasso)",ESL,True),
rd(120,"James, Witten, Hastie and Tibshirani, An Introduction to Statistical Learning, ch. 5–6 (resampling; regularisation)",ISL,True,"The gentler companion to ESL. Read it first if ESL's notation slows you down."),
rd(60,"Domingos, A Few Useful Things to Know About Machine Learning (2012)","https://doi.org/10.1145/2347736.2347755",False),
rd(120,"Bishop, Pattern Recognition and Machine Learning, sections 1.1, 3.1–3.2 (curve fitting; the bias–variance decomposition)",PRML,False))+r'''ex:[
{t:"num",q:md`Fit $y = a + bx$ by least squares to the points $(0, 0)$, $(1, 1)$, $(2, 1)$ and $(3, 3)$. What is the slope $b$?`,a:0.9,tol:1e-9,why:md`$b = \sum(x_i - \bar x)(y_i - \bar y)/\sum(x_i - \bar x)^2 = 4.5/5 = 0.9$.`},
{t:"num",q:md`One-dimensional ridge regression without an intercept has $\sum x_i^2 = 10$ and $\sum x_iy_i = 8$. What is $\hat w$ when $\lambda = 6$?`,a:0.5,tol:1e-9,why:md`$\hat w = \sum x_iy_i/(\sum x_i^2 + \lambda) = 8/16$. Least squares would give $0.8$: ridge shrinks toward zero.`},
{t:"mc",q:md`As the ridge penalty $\lambda$ increases from 0, what typically happens?`,o:["Bias rises and variance falls","Bias falls and variance rises","Both fall","Both rise"],a:0,why:md`Shrinkage makes the fit less sensitive to the particular sample (lower variance) at the price of pulling it away from the truth (higher bias).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:[md`Ridge regression has a unique solution for every $\lambda > 0$, even when $d > n$`,"The lasso can set coefficients exactly to zero","Adding a feature to a least-squares model never increases the training error","Ridge regression gives the same predictions if you rescale a feature","Leave-one-out cross-validation for least squares needs n separate fits"],a:[0,1,2],why:md`$X^\top X + \lambda I$ is positive definite. Ridge penalises all coefficients equally, so it is not scale-invariant: standardise features first. For linear smoothers, LOOCV has a closed form using the diagonal of the hat matrix.`},
{t:"num",q:md`At a test point, a model's squared bias is 0.04 and its variance is 0.09, and the noise variance is 0.25. What is the expected squared prediction error?`,a:0.38,tol:1e-9,why:md`Bias squared plus variance plus irreducible noise: $0.04 + 0.09 + 0.25$.`},
{t:"proof",q:md`Assume $y_i = w^\top x_i + \varepsilon_i$ with $\varepsilon_i\sim\mathcal N(0, \sigma^2)$ independent, and a prior $w\sim\mathcal N(0, \tau^2I)$. Prove that the maximum a posteriori estimate of $w$ is the ridge estimate with $\lambda = \sigma^2/\tau^2$.`,sol:md`By Bayes' rule, $\log p(w\mid\mathcal D) = \log p(\mathcal D\mid w) + \log p(w) + \text{const}$, and
$$\log p(w\mid\mathcal D) = -\frac1{2\sigma^2}\sum_i(y_i - w^\top x_i)^2 - \frac1{2\tau^2}\|w\|^2 + \text{const}.$$
Multiplying by $-2\sigma^2$ (which turns maximisation into minimisation and does not move the optimum), the MAP estimate minimises
$$\sum_i(y_i - w^\top x_i)^2 + \frac{\sigma^2}{\tau^2}\|w\|^2,$$
which is the ridge objective with $\lambda = \sigma^2/\tau^2$. Setting the gradient to zero gives $\hat w = (X^\top X + \lambda I)^{-1}X^\top y$. A Laplace prior gives the lasso in the same way. ∎`}
],
'''+lab("Lab: least squares, ridge, cross-validation and the bias–variance trade-off",r'''1. \`poly_features(x, d)\`: an $n\times d$ array with columns $x, x^2, \ldots, x^d$.
2. \`ols(X, y)\`: least-squares weights (use \`np.linalg.lstsq\`, not an explicit inverse).
3. \`ridge(X, y, lam)\`: return \`(b, w)\`, where the intercept \`b\` is **not** penalised. Centre \`X\` and \`y\`, solve the penalised normal equations, then recover \`b\`.
4. \`kfold_cv_mse(X, y, lam, k, seed)\`: shuffle with \`np.random.default_rng(seed).permutation\`, split with \`np.array_split\`, and return the mean of the \`k\` fold mean squared errors.
5. \`bias_variance(f, x_test, n, sigma, d, lam, trials, seed)\`: for each trial, draw \`n\` inputs uniformly from $[-1, 1]$ and noisy targets $f(x) + \sigma\varepsilon$, fit ridge on degree-\`d\` polynomial features, and predict at \`x_test\`. Return \`(bias2, variance)\`, each averaged over the test points.''',"ml1_sol.py","ml1_test.py")+r'''},''')
mods.append(r'''{id:"ml2",title:"Linear classification: logistic regression and generative classifiers",
brief:md`x`,
'''+reads(
rd(150,"Stanford CS229 lecture notes, ch. 2–4 (classification and logistic regression, generalised linear models, generative learning algorithms)",CS229,True),
rd(180,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 4 (linear methods for classification)",ESL,True),
rd(60,"Ng and Jordan, On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes (NeurIPS 2001)","https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html",True),
rd(150,"Murphy, Probabilistic Machine Learning: An Introduction, ch. 9–10 (linear discriminant analysis; logistic regression)",PML,False))+r'''ex:[
{t:"num",q:md`A logistic regression model has bias $-1$ and weight $2$ on its single feature. What probability does it assign to the positive class at $x = 1$? (4 decimal places)`,a:0.731059,tol:2e-4,why:md`$\sigma(-1 + 2) = \sigma(1) = 1/(1 + e^{-1})\approx0.7311$.`},
{t:"num",q:md`The model predicts $0.8$ for an example whose label is positive. What is its log-loss in nats? (4 decimal places)`,a:0.223144,tol:2e-4,why:md`$-\ln0.8\approx0.2231$. Predicting $0.8$ for a negative example would cost $-\ln0.2\approx1.609$.`},
{t:"mc",q:md`Unregularised logistic regression is trained by gradient descent on linearly separable data. What happens?`,o:["The weights grow without bound while the loss approaches zero","It converges to the maximum-margin separator in finitely many steps","It converges to a finite minimiser","The loss increases"],a:0,why:md`Scaling up any separating $w$ lowers the loss, so no finite minimiser exists. (Soudry et al., 2018, showed that the direction of $w$ converges to the max-margin direction, but the norm diverges.) Regularisation restores a finite optimum.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The mean logistic loss is convex in the weights",md`Its gradient is $X^\top(p - y)/n$, where $p$ holds the predicted probabilities`,"Naive Bayes assumes the features are independent given the class","Gaussian discriminant analysis with a shared covariance matrix has a quadratic decision boundary","Adding the same vector to every class's weights leaves softmax probabilities unchanged"],a:[0,1,2,4],why:md`With a shared covariance the quadratic terms cancel and the boundary is linear (LDA); separate covariances give QDA's quadratic boundary.`},
{t:"num",q:md`One-dimensional Gaussian classes with unit variance: class A has mean 0 and prior 0.8, class B has mean 4 and prior 0.2. Where is the Bayes decision boundary? (3 decimal places)`,a:2.346574,tol:1e-3,why:md`Set $\ln0.8 - x^2/2 = \ln0.2 - (x - 4)^2/2$. Then $-4x + 8 = -\ln4$, so $x = (8 + \ln4)/4\approx2.347$. The boundary moves away from the more probable class.`},
{t:"proof",q:md`Let $\ell(w) = \frac1n\sum_i\big[\log(1 + e^{z_i}) - y_iz_i\big]$ with $z_i = w^\top x_i$ and $y_i\in\{0, 1\}$. Derive its gradient and Hessian, and prove that $\ell$ is convex.`,sol:md`For one term, $\frac{d}{dz}\big[\log(1 + e^z) - yz\big] = \frac{e^z}{1 + e^z} - y = \sigma(z) - y$, and $\nabla_wz_i = x_i$. By the chain rule,
$$\nabla\ell(w) = \frac1n\sum_i(\sigma(z_i) - y_i)x_i = \frac1nX^\top(p - y).$$
Differentiating again, using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$,
$$\nabla^2\ell(w) = \frac1n\sum_i\sigma(z_i)(1 - \sigma(z_i))x_ix_i^\top = \frac1nX^\top SX,$$
where $S$ is diagonal with entries $p_i(1 - p_i)\in(0, \tfrac14]$. For any $v$, $v^\top X^\top SXv = \sum_iS_{ii}(x_i^\top v)^2\ge0$, so the Hessian is positive semidefinite everywhere and $\ell$ is convex. Newton's method on $\ell$ is iteratively reweighted least squares. ∎`}
],
'''+lab("Lab: logistic regression, softmax and naive Bayes",r'''Labels are \`0/1\` for binary problems and \`0..K-1\` for multiclass. Bias terms are columns of ones already in \`X\`.

1. \`sigmoid(z)\`: numerically stable for large positive and negative inputs.
2. \`logistic_loss_grad(w, X, y, lam)\`: return \`(loss, grad)\` for the mean log-loss plus $\tfrac\lambda2\|w\|^2$. Use \`np.logaddexp\`.
3. \`logistic_newton(X, y, lam, iters=25)\`: Newton's method from $w = 0$.
4. \`softmax_loss_grad(W, X, y, lam)\`: \`W\` is $d\times K$. Mean cross-entropy plus $\tfrac\lambda2\|W\|_F^2$, computed with the log-sum-exp trick.
5. \`softmax_fit(X, y, K, lam, lr, iters)\`: gradient descent from zero.
6. \`gnb_fit(X, y, K)\` returns \`(prior, mu, var)\` (add \`1e-9\` to the variances), and \`gnb_predict(params, X)\` returns the most probable class for each row.

The tests check your gradients against finite differences, a habit worth keeping for life.''',"ml2_sol.py","ml2_test.py")+r'''},''')
mods.append(r'''{id:"ml3",title:"Kernels and support vector machines",
brief:md`x`,
'''+reads(
rd(150,"Stanford CS229 lecture notes, ch. 5–6 (kernel methods; support vector machines)",CS229,True),
rd(180,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, sections 4.5 and 12.1–12.3 (separating hyperplanes; support vector machines and kernels)",ESL,True),
rd(60,"Cortes and Vapnik, Support-Vector Networks (1995)","https://doi.org/10.1007/BF00994018",True),
rd(45,"Shalev-Shwartz, Singer, Srebro and Cotter, Pegasos: Primal Estimated sub-GrAdient SOlver for SVM (2011)","https://doi.org/10.1007/s10107-010-0420-4",False),
rd(45,"Rahimi and Recht, Random Features for Large-Scale Kernel Machines (NeurIPS 2007)","https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html",False),
rd(150,"Shalev-Shwartz and Ben-David, Understanding Machine Learning, ch. 15–16 (support vector machines; kernel methods)",UML,False))+r'''ex:[
{t:"num",q:md`A hard-margin SVM in canonical form has $w = (3, 4)$. What is the full width of its margin, $2/\|w\|$?`,a:0.4,tol:1e-9,why:md`$\|w\| = 5$, so the margin is $2/5$. The canonical form fixes $y_i(w^\top x_i + b) = 1$ for the closest points.`},
{t:"num",q:md`How many dimensions does the feature space of the kernel $k(x, z) = (x^\top z + 1)^2$ have, for $x\in\mathbb R^3$?`,a:10,tol:0,why:md`All monomials of degree at most 2 in 3 variables: $\binom{3 + 2}{2} = 10$ (one constant, three linear, three squares, three cross terms).`},
{t:"mc",q:md`What property of an algorithm lets you apply the kernel trick to it?`,o:["It touches the inputs only through inner products between them","It uses a convex loss","It is trained by stochastic gradient descent","Its decision boundary is linear in the input space"],a:0,why:md`Replace every $x^\top z$ by $k(x, z)$ and the algorithm runs implicitly in the feature space of $k$.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Every RBF Gram matrix is positive semidefinite",md`In a soft-margin SVM, points with $0 < \alpha_i < C$ lie exactly on the margin`,md`Increasing $C$ in a soft-margin SVM increases the amount of regularisation`,md`The representer theorem puts the minimiser in the span of $k(x_i, \cdot)$ for the training points`,"Exact kernel methods train in time linear in the number of examples"],a:[0,1,3],why:md`Larger $C$ punishes margin violations harder, which means less regularisation. Exact kernel methods need the $n\times n$ Gram matrix, so memory is quadratic and solving is typically cubic in $n$; this is why random features and Nyström approximations exist.`},
{t:"num",q:md`What is the hinge loss of an example with label $+1$ and score $w^\top x + b = 0.3$?`,a:0.7,tol:1e-9,why:md`$\max(0, 1 - 0.3)$. It is correctly classified but inside the margin, so it still pays.`},
{t:"proof",q:md`Prove that $k(x, z) = (x^\top z)^2$ is a valid kernel on $\mathbb R^d$ by exhibiting a feature map $\phi$ with $k(x, z) = \phi(x)^\top\phi(z)$.`,sol:md`Expand:
$$(x^\top z)^2 = \Big(\sum_ix_iz_i\Big)\Big(\sum_jx_jz_j\Big) = \sum_{i, j}(x_ix_j)(z_iz_j).$$
Let $\phi(x)\in\mathbb R^{d^2}$ have entries $\phi(x)_{ij} = x_ix_j$, that is, $\phi(x) = \operatorname{vec}(xx^\top)$. Then $\phi(x)^\top\phi(z) = \sum_{i, j}x_ix_jz_iz_j = (x^\top z)^2$. Hence every Gram matrix $K_{ab} = k(x_a, x_b) = \phi(x_a)^\top\phi(x_b)$ is a matrix of inner products, which is positive semidefinite, so $k$ is a valid (Mercer) kernel. Computing $k$ costs $O(d)$, while $\phi$ has $d^2$ coordinates: that gap is the whole point of the kernel trick. ∎`}
],
'''+lab("Lab: kernel ridge regression, the SVM dual and Pegasos",r'''Labels for the SVM are $\pm1$, and a constant feature stands in for the bias.

1. \`rbf_kernel(A, B, gamma)\`: the matrix of $\exp(-\gamma\|a - b\|^2)$, vectorised (no Python loops).
2. \`is_psd(K, tol=1e-8)\`: True if the smallest eigenvalue of the symmetrised matrix is at least \`-tol\`.
3. \`kernel_ridge_fit(K, y, lam)\`: the dual coefficients $\alpha = (K + \lambda I)^{-1}y$.
4. \`svm_objective(w, X, y, lam)\`: $\tfrac\lambda2\|w\|^2 + \frac1n\sum_i\max(0, 1 - y_iw^\top x_i)$.
5. \`pegasos(X, y, lam, T, seed)\`: Pegasos with step size $1/(\lambda t)$ and one random example per step.
6. \`svm_dual_cd(X, y, C, epochs, seed=0)\`: dual coordinate ascent for the linear SVM (Hsieh et al., 2008), visiting examples in a random order each epoch. Maintain $w = \sum_i\alpha_iy_ix_i$ as you go. Return \`(w, alpha)\`.

The tests check the representer theorem, the KKT conditions and the duality gap.''',"ml3_sol.py","ml3_test.py")+r'''},''')
mods.append(r'''{id:"ml4",title:"Trees, bagging and boosting",
brief:md`x`,
'''+reads(
rd(240,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, section 9.2 and ch. 10, 15 (trees; boosting and additive trees; random forests)",ESL,True),
rd(60,"Breiman, Random Forests (2001)","https://doi.org/10.1023/A:1010933404324",True),
rd(90,"Friedman, Greedy Function Approximation: A Gradient Boosting Machine (2001)","https://doi.org/10.1214/aos/1013203451",True),
rd(60,"Freund and Schapire, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (1997)","https://doi.org/10.1006/jcss.1997.1504",False),
rd(45,"Chen and Guestrin, XGBoost: A Scalable Tree Boosting System (2016)","https://arxiv.org/abs/1603.02754",False),
rd(45,"Grinsztajn, Oyallon and Varoquaux, Why do tree-based models still outperform deep learning on tabular data? (2022)","https://arxiv.org/abs/2207.08815",False))+r'''ex:[
{t:"num",q:md`A node holds 10 examples from three classes, with counts 5, 3 and 2. What is its Gini impurity?`,a:0.62,tol:1e-9,why:md`$1 - (0.5^2 + 0.3^2 + 0.2^2) = 1 - 0.38$.`},
{t:"num",q:md`An AdaBoost weak learner has weighted error 0.2. What weight $\alpha$ does it receive? (4 decimal places)`,a:0.693147,tol:2e-4,why:md`$\alpha = \tfrac12\ln\frac{1 - 0.2}{0.2} = \tfrac12\ln4 = \ln2$.`},
{t:"num",q:md`A bootstrap sample of size 100 is drawn from 100 examples. What is the probability that a given example is left out? (4 decimal places)`,a:0.366032,tol:2e-4,why:md`$(1 - 1/100)^{100}\approx0.366$, close to $1/e$. These left-out examples give the out-of-bag error estimate.`},
{t:"mc",q:md`What does a random forest add to plain bagging of trees?`,o:["A random subset of features is considered at each split, which decorrelates the trees","Each tree is trained on the residuals of the previous trees","Trees are pruned more aggressively","Examples are reweighted after each tree"],a:0,why:md`Averaging $B$ trees with pairwise correlation $\rho$ leaves variance $\rho\sigma^2 + (1 - \rho)\sigma^2/B$; feature subsampling lowers $\rho$. The other options describe boosting.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Gradient boosting with squared loss fits each new tree to the current residuals","Bagging mainly reduces variance","Boosting with depth-1 stumps produces an additive model with no feature interactions","A single deep, unpruned tree has low variance","Out-of-bag error estimation needs a separate validation set"],a:[0,1,2],why:md`Deep trees are the classic low-bias, high-variance learner, which is why averaging them works. Out-of-bag estimates reuse the examples each tree didn't see.`},
{t:"proof",q:md`AdaBoost starts with weights $D_1(i) = 1/n$ and updates $D_{t+1}(i) = D_t(i)e^{-\alpha_ty_ih_t(x_i)}/Z_t$, where $Z_t$ normalises. Let $F(x) = \sum_t\alpha_th_t(x)$. Prove that the training error of $\operatorname{sign}F$ is at most $\prod_tZ_t$, and that choosing $\alpha_t = \frac12\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$ gives $Z_t = 2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$.`,sol:md`Unrolling the update, $D_{T+1}(i) = \frac{e^{-y_iF(x_i)}}{n\prod_tZ_t}$. Since $D_{T+1}$ sums to 1, $\frac1n\sum_ie^{-y_iF(x_i)} = \prod_tZ_t$. A training mistake has $y_iF(x_i)\le0$, so $\mathbf 1[\text{mistake}]\le e^{-y_iF(x_i)}$, and
$$\text{training error}\le\frac1n\sum_ie^{-y_iF(x_i)} = \prod_tZ_t.$$
For the second part, $Z_t = (1 - \varepsilon_t)e^{-\alpha} + \varepsilon_te^{\alpha}$, summing the weight of correct and incorrect examples. This is convex in $\alpha$, and setting the derivative to zero gives $e^{2\alpha} = (1 - \varepsilon_t)/\varepsilon_t$, the stated $\alpha_t$. Substituting, $Z_t = (1 - \varepsilon_t)\sqrt{\tfrac{\varepsilon_t}{1 - \varepsilon_t}} + \varepsilon_t\sqrt{\tfrac{1 - \varepsilon_t}{\varepsilon_t}} = 2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$. If every $\varepsilon_t\le\tfrac12 - \gamma$, then $Z_t\le\sqrt{1 - 4\gamma^2}\le e^{-2\gamma^2}$, and the training error falls exponentially in $T$. ∎`}
],
'''+lab("Lab: decision trees, AdaBoost and gradient boosting",r'''1. \`gini(y)\`: the Gini impurity of a label array.
2. \`best_stump(X, y, w)\`: labels $\pm1$ with example weights \`w\`. A stump predicts \`s\` when \`x[j] > t\` and \`-s\` otherwise. Search every feature, every midpoint between distinct sorted values (and $\pm\infty$), and both polarities, using cumulative sums rather than a loop over thresholds. Return \`(j, t, s, weighted_error)\`.
3. \`stump_predict(stump, X)\`, where \`stump\` starts with \`(j, t, s)\`.
4. \`adaboost(X, y, T)\`: return a list of \`(alpha, (j, t, s), error)\`; and \`adaboost_predict(model, X)\`.
5. \`fit_tree(X, y, max_depth, min_leaf=1)\`: a regression tree minimising squared error. A leaf is \`{"leaf": value}\`; an internal node is \`{"j", "t", "l", "r"}\`, sending \`x[j] <= t\` left. Never create a leaf with fewer than \`min_leaf\` examples. \`predict_tree(tree, X)\`.
6. \`gradient_boost(X, y, T, lr, depth)\`: squared loss, starting from the mean. Return \`(f0, trees)\`; and \`gb_predict(model, X, lr)\`.''',"ml4_sol.py","ml4_test.py")+r'''},''')
mods.append(r'''{id:"ml5",title:"Unsupervised learning: clustering and dimensionality reduction",
brief:md`x`,
'''+reads(
rd(120,"Stanford CS229 lecture notes, ch. 10–12 (clustering and k-means, EM, principal components analysis)",CS229,True),
rd(180,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, sections 14.3 and 14.5 (cluster analysis; principal components, curves and surfaces)",ESL,True),
rd(45,"Arthur and Vassilvitskii, k-means++: The Advantages of Careful Seeding (2007)","https://dl.acm.org/doi/10.5555/1283383.1283494",True),
rd(60,"Shlens, A Tutorial on Principal Component Analysis (2014)","https://arxiv.org/abs/1404.1100",False),
rd(30,"Wattenberg, Viégas and Johnson, How to Use t-SNE Effectively (Distill, 2016)","https://distill.pub/2016/misread-tsne/",False),
rd(60,"von Luxburg, A Tutorial on Spectral Clustering (2007)","https://arxiv.org/abs/0711.0189",False))+r'''ex:[
{t:"num",q:md`Run k-means with $k = 2$ on the one-dimensional points 0, 2, 10 and 12. What is the inertia (the sum of squared distances to the assigned centres) of the optimal clustering?`,a:4,tol:0,why:md`Clusters $\{0, 2\}$ and $\{10, 12\}$ with centres 1 and 11: four squared distances of 1 each.`},
{t:"num",q:md`A covariance matrix has eigenvalues 5, 3, 1.5 and 0.5. What fraction of the variance do the first two principal components explain?`,a:0.8,tol:1e-9,why:md`$(5 + 3)/(5 + 3 + 1.5 + 0.5) = 8/10$.`},
{t:"num",q:md`With the same eigenvalues, what is the mean squared reconstruction error per example after projecting onto the first two components?`,a:2,tol:1e-9,why:md`The discarded eigenvalues, $1.5 + 0.5$. PCA's reconstruction error is exactly the variance in the directions it drops.`},
{t:"mc",q:md`What does k-means++ seeding guarantee?`,o:[md`An expected objective within $O(\log k)$ of the optimum, before any Lloyd iterations`,"The global optimum after Lloyd's iterations","One centre in every true cluster","Linear running time in k"],a:0,why:md`Sampling each new centre with probability proportional to its squared distance from the existing ones gives an $O(\log k)$-competitive solution in expectation (Arthur and Vassilvitskii, 2007).`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Each step of Lloyd's algorithm never increases the k-means objective","Lloyd's algorithm always finds the global optimum","Principal directions are eigenvectors of the sample covariance matrix","PCA's components do not change when you rescale one feature","Distances between well-separated clusters in a t-SNE plot are reliable","k-means is a limit of EM for a Gaussian mixture with shared isotropic variance tending to zero"],a:[0,2,5],why:md`k-means minimisation is NP-hard and Lloyd's finds local optima. PCA is scale-sensitive, so standardise features measured in different units. t-SNE preserves neighbourhoods, not global distances.`},
{t:"proof",q:md`Let $\Sigma$ be a symmetric positive semidefinite covariance matrix. Prove that the unit vector $u$ maximising the projected variance $u^\top\Sigma u$ is an eigenvector for the largest eigenvalue $\lambda_1$, and that the maximum is $\lambda_1$.`,sol:md`Write $\Sigma = Q\Lambda Q^\top$ with orthonormal eigenvectors $q_1, \ldots, q_d$ and $\lambda_1\ge\cdots\ge\lambda_d\ge0$. Any unit vector is $u = \sum_ic_iq_i$ with $\sum_ic_i^2 = 1$, and
$$u^\top\Sigma u = \sum_i\lambda_ic_i^2\le\lambda_1\sum_ic_i^2 = \lambda_1.$$
Equality holds at $u = q_1$ ($c_1 = 1$), so the maximum is $\lambda_1$, attained by an eigenvector of $\lambda_1$ (and only by vectors in its eigenspace). Alternatively, the Lagrangian $u^\top\Sigma u - \lambda(u^\top u - 1)$ has stationarity condition $\Sigma u = \lambda u$, so stationary points are eigenvectors and the objective there equals the eigenvalue. Repeating under orthogonality constraints gives the later components. ∎`}
],
'''+lab("Lab: k-means++ and principal component analysis",r'''1. \`sq_dists(X, C)\`: the $n\times k$ matrix of squared Euclidean distances, vectorised and clipped at zero.
2. \`kmeans_pp_init(X, k, rng)\`: choose the first centre uniformly, then each next one with probability proportional to its squared distance from the nearest chosen centre. \`rng\` is a NumPy \`Generator\`.
3. \`kmeans(X, k, seed, iters=100)\`: Lloyd's algorithm from k-means++ seeding with \`np.random.default_rng(seed)\`. Record the inertia at each assignment step and stop when the centres stop moving. Return \`(centres, labels, history)\`.
4. \`pca(X, k)\`: centre the data and use the SVD. Return \`(components, explained_variance, mean)\`, where \`components\` is $k\times d$ with orthonormal rows and the variances use the $n - 1$ denominator.
5. \`reconstruct(X, components, mean)\`: project onto the components and map back.''',"ml5_sol.py","ml5_test.py")+r'''},''')
mods.append(r'''{id:"ml6",title:"Evaluation, validation and the craft of machine learning",
brief:md`x`,
'''+reads(
rd(120,"Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, ch. 7 (model assessment and selection), especially section 7.10.2 (the wrong and right way to do cross-validation)",ESL,True),
rd(60,"Fawcett, An Introduction to ROC Analysis (2006)","https://doi.org/10.1016/j.patrec.2005.10.010",True),
rd(45,"Kaufman, Rosset, Perlich and Stitelman, Leakage in Data Mining: Formulation, Detection, and Avoidance (2012)","https://doi.org/10.1145/2382577.2382579",True),
rd(45,"Guo, Pleiss, Sun and Weinberger, On Calibration of Modern Neural Networks (2017)","https://arxiv.org/abs/1706.04599",False),
rd(45,"Varma and Simon, Bias in error estimation when using cross-validation for model selection (2006)","https://doi.org/10.1186/1471-2105-7-91",False),
rd(45,"Recht, Roelofs, Schmidt and Shankar, Do ImageNet Classifiers Generalize to ImageNet? (2019)","https://arxiv.org/abs/1902.10811",False))+r'''ex:[
{t:"num",q:md`A classifier has 30 true positives, 10 false positives and 20 false negatives. What is its F1 score? (4 decimal places)`,a:0.666667,tol:2e-4,why:md`Precision $30/40 = 0.75$, recall $30/50 = 0.6$, and F1 $= 2(0.75)(0.6)/(0.75 + 0.6) = 2/3$.`},
{t:"num",q:md`A screening test has sensitivity 0.99 and specificity 0.99, and the condition has prevalence 0.001. What is the precision (positive predictive value)? (4 decimal places)`,a:0.090164,tol:2e-4,why:md`True positives $0.001\times0.99 = 0.00099$; false positives $0.999\times0.01 = 0.00999$. Precision $= 0.00099/0.01098\approx0.090$: over 90% of alarms are false. Base rates matter.`},
{t:"mc",q:md`What does the area under the ROC curve equal?`,o:["The probability that a randomly chosen positive is scored above a randomly chosen negative (ties count half)","The accuracy at the best threshold","The average precision","The fraction of examples ranked correctly"],a:0,why:md`This is the Mann–Whitney U statistic, normalised. The lab computes AUC this way and checks it against the area under the curve.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["Accuracy is a good headline metric when 99% of examples are negative","AUC is unchanged by any strictly increasing transformation of the scores","Tuning hyperparameters on the test set makes the test estimate optimistic","Selecting features on the full dataset before cross-validation leaks label information","A model with high AUC is necessarily well calibrated","Random train/test splits are appropriate for evaluating a time-series forecaster"],a:[1,2,3],why:md`A constant "negative" classifier scores 99% accuracy. AUC depends only on the ranking, so it says nothing about calibration. Time series need splits that respect time order, or the future leaks into training.`},
{t:"num",q:md`Calibration with two bins: 400 examples with mean confidence 0.9 and accuracy 0.8, and 600 examples with mean confidence 0.6 and accuracy 0.65. What is the expected calibration error?`,a:0.07,tol:1e-9,why:md`$0.4\times|0.9 - 0.8| + 0.6\times|0.6 - 0.65| = 0.04 + 0.03$.`},
{t:"proof",q:md`Scores have no ties. Let the ROC curve be traced by lowering a threshold through the sorted scores, so that each positive moves the curve up by $1/n_+$ and each negative moves it right by $1/n_-$. Prove that the area under this curve equals the fraction of (positive, negative) pairs in which the positive has the higher score.`,sol:md`The curve is a staircase. Each negative contributes a horizontal step of width $1/n_-$, taken at the height reached so far, which is $(\text{number of positives scored above it})/n_+$. The area is the sum of these rectangles:
$$\text{AUC} = \sum_{j\in\text{neg}}\frac1{n_-}\cdot\frac{\#\{i\in\text{pos}: s_i > s_j\}}{n_+} = \frac1{n_+n_-}\sum_{i\in\text{pos}}\sum_{j\in\text{neg}}\mathbf 1[s_i > s_j].$$
That is the fraction of correctly ordered pairs, $P(S_+ > S_-)$ for a random positive and negative. With ties, the curve takes a diagonal step, whose trapezoid contributes half of each tied pair, matching the convention that ties count $\tfrac12$. ∎`}
],
'''+lab("Lab: metrics, calibration and honest cross-validation",r'''Binary labels may be booleans or \`0/1\`.

1. \`confusion(y, yhat)\` returns \`(tp, fp, fn, tn)\`; \`precision_recall_f1(y, yhat)\` (use 0 when undefined).
2. \`ranks(s)\` (1-based, ties get their average rank) and \`roc_auc(y, s)\` via the rank-sum formula.
3. \`roc_curve(y, s)\`: arrays \`(fpr, tpr)\` starting at $(0, 0)$, with one point per distinct threshold.
4. \`average_precision(y, s)\`: $\sum_k(R_k - R_{k-1})P_k$ over distinct thresholds.
5. \`ece(p, y, bins=10)\`: expected calibration error with equal-width bins.
6. \`stratified_kfold(y, k, seed)\`: a list of \`k\` sorted test-index arrays that partition the data, with each class spread as evenly as possible.
7. \`nearest_centroid(Xtr, ytr, Xte)\`, \`top_features(X, y, m)\` (the \`m\` features with the largest absolute correlation with \`y\`) and \`cv_accuracy(X, y, m, k, seed, select_inside)\`. With \`select_inside=False\`, select features once on all the data before cross-validating (the wrong way); with \`True\`, select inside each training fold. The test runs both on pure noise.''',"ml6_sol.py","ml6_test.py")+r'''},''')
mods.append(r'''{id:"ml7",title:"Learning theory: PAC learning, VC dimension and generalisation",
brief:md`x`,
'''+reads(
rd(360,"Shalev-Shwartz and Ben-David, Understanding Machine Learning, ch. 2–6 (a gentle start, PAC learning, uniform convergence, the bias–complexity trade-off, VC dimension)",UML,True,"The standard modern text for this module. Chapter 26 covers Rademacher complexity."),
rd(90,"Stanford CS229 lecture notes, ch. 8 (generalisation and regularisation, including double descent)",CS229,True),
rd(45,"Zhang, Bengio, Hardt, Recht and Vinyals, Understanding deep learning requires rethinking generalization (2017)","https://arxiv.org/abs/1611.03530",True),
rd(45,"Belkin, Hsu, Ma and Mandal, Reconciling modern machine learning practice and the bias–variance trade-off (2019)","https://arxiv.org/abs/1812.11118",True),
rd(60,"Valiant, A Theory of the Learnable (1984)","https://doi.org/10.1145/1968.1972",False),
rd(90,"Nakkiran, Kaplun, Bansal, Yang, Barak and Sutskever, Deep Double Descent: Where Bigger Models and More Data Hurt (2019)","https://arxiv.org/abs/1912.02292",False))+r'''ex:[
{t:"num",q:md`A finite hypothesis class has 1,000 hypotheses, and the target is in the class. How many examples guarantee, with probability at least 0.99, that every consistent hypothesis has true error at most 0.05? Use $n\ge(\ln|H| + \ln(1/\delta))/\varepsilon$.`,a:231,tol:0,why:md`$(\ln1000 + \ln100)/0.05\approx230.26$, rounded up to 231.`},
{t:"num",q:md`What is the VC dimension of linear classifiers (half-planes with a bias) in $\mathbb R^2$?`,a:3,tol:0,why:md`Three points in general position can be shattered, but no four points can: either one lies in the triangle of the other three, or they form a convex quadrilateral whose diagonals cannot be split (the XOR labelling). In general, $d + 1$ in $\mathbb R^d$.`},
{t:"num",q:md`Sauer's lemma bounds the growth function of a class with VC dimension $d$ by $\sum_{i=0}^d\binom ni$. Evaluate the bound for $d = 3$ and $n = 10$.`,a:176,tol:0,why:md`$1 + 10 + 45 + 120 = 176$, far below $2^{10} = 1024$. Polynomial growth is what makes uniform convergence possible.`},
{t:"mc",q:md`What does the no-free-lunch theorem say?`,o:["Averaged over all possible target functions, every learner has the same expected error off the training set","No learner can reach zero training error","Deep networks need more data than linear models","Every hypothesis class with infinite VC dimension is useless in practice"],a:0,why:md`Learning is only possible because we assume something about the target: an inductive bias. Theory makes the assumption explicit through the hypothesis class or a prior.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["A class with d real parameters always has VC dimension d","For binary classification, finite VC dimension is necessary and sufficient for PAC learnability","Standard image networks can fit completely random labels on their training set","Hoeffding's inequality bounds the generalisation gap of a single hypothesis fixed before seeing the data","In double descent, test error peaks near the interpolation threshold","Classical VC bounds explain why very large neural networks generalise well"],a:[1,2,3,4],why:md`$\{x\mapsto\operatorname{sign}\sin(\theta x)\}$ has one parameter and infinite VC dimension. VC bounds for networks with millions of parameters are vacuous, and explaining their generalisation remains open: Zhang et al. (2017) is the famous demonstration.`},
{t:"proof",q:md`Let $H$ be finite and the target $f\in H$ (the realisable case). Prove that if $n\ge\frac1\varepsilon\big(\ln|H| + \ln\frac1\delta\big)$, then with probability at least $1 - \delta$ over an i.i.d. sample of size $n$, every $h\in H$ consistent with the sample has true error at most $\varepsilon$.`,sol:md`Call $h$ bad if its true error exceeds $\varepsilon$. A fixed bad $h$ agrees with the label of one random example with probability less than $1 - \varepsilon$, so it is consistent with all $n$ independent examples with probability at most $(1 - \varepsilon)^n\le e^{-\varepsilon n}$. By the union bound over at most $|H|$ bad hypotheses,
$$P(\text{some bad }h\text{ is consistent})\le|H|e^{-\varepsilon n}.$$
This is at most $\delta$ when $\varepsilon n\ge\ln|H| + \ln\frac1\delta$, which is the stated condition. On the complementary event, which has probability at least $1 - \delta$, every consistent hypothesis has error at most $\varepsilon$. ∎`}
],
'''+lab("Lab: sample complexity, shattering, Rademacher complexity and double descent",r'''1. \`pac_sample_complexity(h_size, eps, delta)\` (realisable case, rounded up) and \`agnostic_bound(h_size, n, delta)\` $= \sqrt{(\ln|H| + \ln(2/\delta))/(2n)}$.
2. \`interval_labelings(xs)\`: the set of 0/1 tuples (in sorted order of \`xs\`) that intervals $[a, b]$ can produce, labelling points inside as 1.
3. \`rect_shatters(points)\`: True if axis-aligned rectangles shatter the given 2-D points. Hint: a labelling is achievable if and only if the bounding box of the positives contains no negative.
4. \`rademacher_thresholds(x, trials, seed)\`: the empirical Rademacher complexity of $\{x\mapsto s\cdot\operatorname{sign}(x - t)\}$ (both orientations), estimated with \`trials\` random sign vectors drawn by \`np.random.default_rng(seed)\`. Compute each supremum exactly with prefix sums.
5. \`double_descent(n, p_list, d, noise, trials, seed)\`: a linear target $\beta\sim\mathcal N(0, I/d)$; for each \`p\`, fit the **minimum-norm** least-squares solution (\`np.linalg.pinv\`) on \`p\` random ReLU features $\max(0, Vx)$ with $V_{ij}\sim\mathcal N(0, 1/d)$, from \`n\` noisy training examples, and measure the test error against the noiseless target on 500 fresh inputs. Return the median over trials for each \`p\`.''',"ml7_sol.py","ml7_test.py")+r'''},''')
exam=r'''exam:{intro:"Closed book. A calculator is fine. Pass at 80%.",problems:[
{t:"num",q:md`One-dimensional ridge regression without an intercept: $\sum x_i^2 = 4$, $\sum x_iy_i = 6$ and $\lambda = 2$. What is $\hat w$?`,a:1,tol:1e-9,why:md`$6/(4 + 2) = 1$, against $1.5$ for least squares.`},
{t:"num",q:md`A logistic regression model outputs probability 0.9. What is the log-odds $w^\top x$? (4 decimal places)`,a:2.197225,tol:2e-4,why:md`$\ln(0.9/0.1) = \ln9\approx2.1972$.`},
{t:"num",q:md`A random forest averages 100 trees, each with prediction variance 1 and pairwise correlation 0.3. What is the variance of the average?`,a:0.307,tol:1e-9,why:md`$\rho\sigma^2 + (1 - \rho)\sigma^2/B = 0.3 + 0.7/100$. More trees cannot get below $\rho\sigma^2$; only decorrelation can.`},
{t:"num",q:md`AdaBoost's first three weak learners have weighted errors 0.3, 0.25 and 0.2. What upper bound on the training error does $\prod_t2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$ give? (3 decimal places)`,a:0.63498,tol:1e-3,why:md`$0.9165\times0.8660\times0.8\approx0.635$.`},
{t:"mc",q:md`You choose among 50 hyperparameter settings by 5-fold cross-validation and report the best CV score as your expected accuracy. What is wrong, and what is the fix?`,o:["The best score is optimistically biased by the selection; use nested cross-validation or a held-out test set","Nothing, cross-validation is unbiased","5 folds are too few; use 10","The settings should be chosen at random"],a:0,why:md`Taking a maximum over many noisy estimates selects for luck (Varma and Simon, 2006). Assess the whole selection procedure on data it never saw.`},
{t:"num",q:md`What is the VC dimension of axis-aligned rectangles in the plane?`,a:4,tol:0,why:md`A diamond of four points is shattered. Among any five points, label positive the ones with the extreme left, right, top and bottom coordinates (at most four points), and some remaining point lies inside their bounding box and cannot be labelled negative.`},
{t:"multi",q:md`Which statements are true? Select all that apply.`,o:["The hinge loss and the logistic loss are both convex upper bounds on the 0–1 loss (up to scaling)","PCA should be applied to standardised features when features have different units","k-means can be kernelised because it uses only distances, which are inner products","The test error of minimum-norm least squares can decrease as features are added past the interpolation threshold","Gradient boosting is immune to overfitting as the number of trees grows"],a:[0,1,2,3],why:md`Boosting does overfit eventually; shrinkage (a small learning rate), subsampling, depth limits and early stopping control it.`},
{t:"proof",q:md`Prove that neither step of Lloyd's algorithm increases the k-means objective $J = \sum_i\|x_i - \mu_{c(i)}\|^2$, and conclude that the algorithm terminates.`,sol:md`**Assignment step.** With centres fixed, each $x_i$ is assigned to $\arg\min_j\|x_i - \mu_j\|^2$, which minimises its own term, so $J$ cannot increase.

**Update step.** With assignments fixed, $J$ splits into a sum over clusters of $\sum_{i\in C_j}\|x_i - \mu_j\|^2$. This is convex in $\mu_j$ with gradient $2\sum_{i\in C_j}(\mu_j - x_i)$, which vanishes at the mean of $C_j$, so setting $\mu_j$ to the cluster mean minimises each term and $J$ cannot increase.

**Termination.** $J$ is bounded below by 0 and never increases. There are finitely many assignments ($k^n$), each determining the centres, so if ties are broken consistently and the algorithm stops when no assignment changes, no assignment can repeat with a strictly larger objective, and it terminates after finitely many steps, at a local optimum. (Worst-case iteration counts can be exponential, though in practice convergence is fast.) ∎`}
]},'''
project=r'''project:{hours:16,title:"Tabular machine learning, done properly",
brief:md`Take one real tabular prediction problem from raw data to a defensible result, using the models you built in this course and comparing them honestly with professional libraries.

**Data.** Choose a public classification dataset with at least 10,000 rows and mixed feature types: for example UCI Adult (income), the Bank Marketing dataset, or a credit-default dataset from OpenML. Write down the prediction target, who would use the model, and the cost of each kind of error **before** looking at results.

**Requirements**

1. **Protocol.** Hold out a test set once, at the start, and do not touch it until the end. Use stratified $k$-fold cross-validation on the rest, with every preprocessing step (imputation, scaling, encoding, feature selection) fitted inside the folds. Write a short leakage audit: which columns could leak the label, and why you kept or dropped them.
2. **Your models.** Using your own code from the labs: regularised logistic regression (with one-hot encoding), a kernel method on a subsample, and gradient-boosted trees. Tune each with nested cross-validation.
3. **Library models.** Compare with scikit-learn's logistic regression and with XGBoost or LightGBM. Explain any gap between your implementation and the library's.
4. **Evaluation.** Report ROC AUC, average precision and log-loss with bootstrap confidence intervals (DE 201), a reliability diagram with ECE before and after recalibration (Platt or isotonic), and a decision threshold chosen from your stated error costs.
5. **Learning curves.** Plot validation performance against training-set size for two models, and say whether more data or a better model would help more.
6. **Fairness check.** Compare error rates across one sensitive attribute, and discuss what the differences do and do not tell you.

**Write-up (four pages):** the problem framing, the protocol, a results table with uncertainty, the calibration and threshold analysis, learning curves, the fairness check, and what you would do with another month.`,
rubric:["Test set untouched until the end; all preprocessing inside the folds; leakage audit","Own implementations of three model families, tuned with nested CV","Honest comparison with library implementations","Metrics with confidence intervals, calibration and a cost-based threshold","Learning curves with a clear conclusion","Clear write-up, including the fairness check and its limits"]}
});'''
head=r'''DE.course({
id:"ml",code:"DE 303",zone:3,order:3,title:"Machine Learning",
tagline:"Supervised and unsupervised learning from first principles: linear models, kernels, trees and ensembles, clustering and PCA, rigorous evaluation, and the theory of generalisation.",
modeled:[["Stanford CS229 Machine Learning","https://cs229.stanford.edu/"],["CMU 10-701 Introduction to Machine Learning","https://www.cs.cmu.edu/~10701/"]],
texts:[["Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (free PDF)","https://hastie.su.domains/ElemStatLearn/"],["Stanford CS229 lecture notes (free PDF)","https://cs229.stanford.edu/main_notes.pdf"],["Shalev-Shwartz and Ben-David, Understanding Machine Learning (free PDF)","https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"],["James, Witten, Hastie and Tibshirani, An Introduction to Statistical Learning (free PDF)","https://www.statlearning.com/"]],
prereq:["stat","opt"],
intro:md`Machine learning is the study of algorithms that improve with data. Before deep learning, the field had already worked out most of what matters: how to fit a model, how to stop it fitting noise, how to tell whether it works, and why it should work at all. Every one of those lessons still applies to a trillion-parameter language model, and gradient-boosted trees still win most tabular problems.

The course follows Stanford's CS229, with *The Elements of Statistical Learning* as the main text and Shalev-Shwartz and Ben-David for theory. It assumes DE 201 Statistical Inference and DE 202 Optimization: you will use maximum likelihood, the bootstrap, convexity and gradient methods constantly.

**Format.** Seven modules, each with a lab you implement in NumPy from scratch and that is tested against exact answers: ridge and cross-validation, logistic and softmax regression with gradient checks, the SVM dual with its KKT conditions, AdaBoost and gradient boosting, k-means++ and PCA, the metrics and the wrong way to cross-validate, and double descent.`,
modules:[
'''
assemble(head,mods,exam,project,'/home/user/deepend/content/3-3-ml.js')
