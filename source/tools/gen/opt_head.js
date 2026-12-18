DE.course({
id:"opt",code:"DE 202",zone:2,order:2,title:"Optimization",
tagline:"Convexity, gradient methods and their rates, duality, stochastic and adaptive optimisers, and the nonconvex landscape of deep learning.",
modeled:[["Stanford EE364a Convex Optimization (Stephen Boyd)","https://web.stanford.edu/class/ee364a/"],["CMU 10-725 Convex Optimization (Ryan Tibshirani)","https://www.stat.cmu.edu/~ryantibs/convexopt/"]],
texts:[["Boyd and Vandenberghe, Convex Optimization (free PDF)","https://web.stanford.edu/~boyd/cvxbook/"],["Sébastien Bubeck, Convex Optimization: Algorithms and Complexity (free)","https://arxiv.org/abs/1405.4980"],["Nocedal and Wright, Numerical Optimization, 2nd ed. (Springer)","https://link.springer.com/book/10.1007/978-0-387-40065-5"]],
prereq:["la","calc"],
intro:md`Every model in this curriculum is trained by an optimiser, and most of the folklore of deep learning (learning-rate warmup, why Adam needs decoupled weight decay, why momentum helps, why the loss spikes) is optimisation theory in disguise. This course gives you that theory properly: what convexity buys, exactly how fast gradient methods converge and why the condition number sets the price, how Lagrangian duality turns constraints into prices and yields SVMs, maximum-entropy models and the closed form behind DPO, how stochastic and adaptive methods behave, and what is known (and not known) about nonconvex landscapes.

It follows Stanford's EE364a for convexity and duality and the first-order-methods literature (Nesterov, Bubeck, Bottou–Curtis–Nocedal) for algorithms. Every rate you prove, you also measure.

**Format.** Five modules. Four labs implement and race the algorithms: gradient descent against heavy ball and Nesterov, projection and KKT certificates, SGD against Adam and AdamW, ISTA against FISTA on the lasso.`,
modules:[
