## Learning without labels

Most data have no labels. Unsupervised learning looks for structure anyway: groups (clustering), low-dimensional coordinates (dimensionality reduction), or the full density (DE 302's mixtures and, later, the generative models of DE 405). Without labels there is no test error to settle arguments, so each method is defined by the objective it optimises, and it is worth knowing exactly what that objective rewards.

## k-means

Given $k$, **k-means** chooses centres $\mu_1, \ldots, \mu_k$ and an assignment $c(i)$ of points to centres to minimise the **inertia**
$$J = \sum_i\|x_i - \mu_{c(i)}\|^2.$$
Minimising $J$ exactly is NP-hard, even for $k = 2$. **Lloyd's algorithm** alternates two steps, each of which solves its own subproblem exactly:

- **assign** each point to its nearest centre;
- **update** each centre to the mean of its points.

Neither step increases $J$ (the exam asks you to prove it), and there are finitely many assignments, so the algorithm terminates, at a local optimum that depends heavily on the starting centres. Each iteration costs $O(nkd)$.

k-means is the limit of EM for a Gaussian mixture (DE 302) with shared covariance $\sigma^2I$ as $\sigma\to0$: the soft responsibilities become hard assignments. That tells you what k-means assumes: roughly spherical clusters of similar size.

## Careful seeding: k-means++

Random initial centres often land two in one true cluster and none in another, and Lloyd's algorithm cannot recover. **k-means++** (Arthur and Vassilvitskii, 2007) picks the first centre uniformly at random, then each subsequent centre with probability proportional to $D(x)^2$, its squared distance to the nearest centre chosen so far. Far-away points are likely to be chosen, so the seeds spread out, and the expected inertia of the seeding alone is within a factor $O(\log k)$ of optimal. Every major library uses it by default.

:::check Why square the distance in k-means++, rather than sampling proportionally to $D(x)$?
Squaring matches the objective, which is a sum of squared distances, and it is what the $O(\log k)$ proof uses. It also favours far-away points more strongly. The lab measures how often your seeding places one centre in each of four separated clusters, and compares with about 9% for uniform seeding.
:::

:::pitfall Choosing k
Inertia always decreases as $k$ grows (with $k = n$ it is zero), so it cannot choose $k$ by itself. Use an "elbow" in the inertia curve, the silhouette score, a likelihood-based criterion like BIC on a Gaussian mixture, or, best of all, the downstream task the clusters are for.
:::

## Principal component analysis

PCA finds orthogonal directions of maximal variance. Centre the data matrix $X$ ($n\times d$) and form the sample covariance $\Sigma = \frac1{n-1}X^\top X$. The first principal direction maximises $u^\top\Sigma u$ over unit vectors $u$, and the proof exercise shows that it is the top eigenvector of $\Sigma$; the next directions are the following eigenvectors. Equivalently, in the **SVD** $X = USV^\top$, the principal directions are the rows of $V^\top$ and the variances are $s_j^2/(n-1)$. The SVD route is more accurate, because it never forms $X^\top X$.

PCA has a second, equivalent characterisation: projecting onto the top $k$ directions gives the best rank-$k$ approximation of the data in squared error (the **Eckart–Young theorem**, DE 102). The mean squared reconstruction error per example is exactly the sum of the discarded eigenvalues, scaled by $(n-1)/n$. So the "fraction of variance explained", $\sum_{j\le k}\lambda_j/\sum_j\lambda_j$, is also one minus the relative reconstruction error.

:::example Eigenfaces and the curse of dimensionality
Turk and Pentland (1991) ran PCA on face images of tens of thousands of pixels and found that a few dozen components captured most of the variation: the **eigenfaces**. Natural data typically lie near a much lower-dimensional set than their ambient dimension suggests, the **manifold hypothesis**, which is part of why learning in high dimensions is possible at all.
:::

PCA is linear and scale-sensitive. If one feature is in metres and another in millimetres, the second dominates; standardise first unless the units are comparable. Probabilistic PCA (Tipping and Bishop, 1999) recasts it as a latent-variable model fitted by EM, and its nonlinear descendants are autoencoders and the variational autoencoders of DE 405.

## Beyond linear: spectral clustering and t-SNE

k-means cannot separate two interleaved crescents, because no centre-based rule can. **Spectral clustering** builds a similarity graph on the points, takes the bottom eigenvectors of its **graph Laplacian**, and runs k-means in that embedding, which follows the shape of the data rather than straight-line distances (von Luxburg's tutorial is the reference).

For visualisation, **t-SNE** and **UMAP** map points to two dimensions so that neighbours stay neighbours. They are excellent for spotting clusters, and dangerous to over-read: cluster sizes and distances between clusters in the plot mean little, and the picture changes with the perplexity setting. Read the Distill article before trusting any such plot, including the ones in interpretability papers.

## In the lab

You will implement vectorised squared distances, k-means++ seeding, Lloyd's algorithm with a recorded objective that must never increase, PCA by the SVD, and reconstruction. The tests check the eigenvalue identity and the exact reconstruction-error formula.
