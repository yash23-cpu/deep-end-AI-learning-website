## Three ways to get a derivative

1. **Symbolic** differentiation manipulates formulas, the way a computer algebra system does. It's exact, but expressions swell: differentiating a product of $n$ factors produces $n$ terms, each with $n-1$ factors, and nested compositions repeat shared subexpressions exponentially. It also can't handle loops, branches or recursion.
2. **Numerical** differentiation uses finite differences. It's easy, but it carries truncation and rounding error, and a gradient in $n$ variables costs $O(n)$ function evaluations. It's fine for checking and useless for training.
3. **Automatic** differentiation (AD) applies the chain rule to the actual sequence of elementary operations a program executes. It's exact up to floating point, handles arbitrary control flow (it differentiates the path the program actually took), and in reverse mode it computes a full gradient for a small constant multiple of the cost of evaluating $f$.

AD is neither symbolic nor numerical. It never builds a formula for $f'$, and it never takes a limit. It evaluates derivatives *numerically at a point*, using *exact* local rules.

## The computational graph

Any program that evaluates $f(x)$ can be written as a sequence of elementary operations $v_i = \phi_i(v_{\text{parents}(i)})$, each with a known local derivative. This list is called the **evaluation trace** (or Wengert list). For $f(x_1, x_2) = x_1x_2 + \sin x_1$ at $(x_1, x_2) = (2, 3)$:

| Node | Definition | Value | Local partials |
|---|---|---|---|
| $v_1$ | $x_1$ | 2 | — |
| $v_2$ | $x_2$ | 3 | — |
| $v_3$ | $v_1v_2$ | 6 | $\partial v_3/\partial v_1 = v_2 = 3$, $\partial v_3/\partial v_2 = v_1 = 2$ |
| $v_4$ | $\sin v_1$ | $0.909$ | $\partial v_4/\partial v_1 = \cos v_1 = -0.416$ |
| $v_5$ | $v_3 + v_4$ | $6.909$ | $1, 1$ |

$v_1$ has two children, $v_3$ and $v_4$. That fan-out is where the "sum over paths" of the multivariable chain rule will show up.

## Forward mode: push tangents forward

Pick one input direction, say $x_1$. Carry alongside each value $v_i$ its **tangent** $\dot v_i = \partial v_i/\partial x_1$, computed in the same forward sweep:
$$\dot v_i = \sum_{p \in \text{parents}(i)}\frac{\partial\phi_i}{\partial v_p}\,\dot v_p.$$
In the example, seed $\dot v_1 = 1$ and $\dot v_2 = 0$. Then $\dot v_3 = 3\cdot1 + 2\cdot 0 = 3$, $\dot v_4 = -0.416$, and $\dot v_5 = 3 - 0.416 = 2.584$, which is $\partial f/\partial x_1 = x_2 + \cos x_1$. ✓

Elegantly, this is just arithmetic with **dual numbers** $a + b\varepsilon$, where $\varepsilon \ne 0$ but $\varepsilon^2 = 0$:
$$(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon,$$
which is the product rule for free. For any smooth $g$, Taylor's theorem gives $g(a + b\varepsilon) = g(a) + g'(a)\,b\,\varepsilon$ exactly, because every higher power of $\varepsilon$ vanishes. Overload the operators on a `Dual` class (DE 101 module 4) and *any* Python function built from them returns its own derivative. One forward pass yields one **Jacobian–vector product** $J\dot x$, one directional derivative. The full gradient of $f:\mathbb R^n\to\mathbb R$ needs $n$ passes.

:::check Evaluate $f(x) = x\sin x$ on the dual number $\pi + \varepsilon$. What do you get?
$(\pi + \varepsilon)\sin(\pi + \varepsilon) = (\pi + \varepsilon)(\sin\pi + \cos\pi\,\varepsilon) = (\pi + \varepsilon)(0 - \varepsilon) = -\pi\varepsilon - \varepsilon^2 = 0 - \pi\varepsilon$. So $f(\pi) = 0$ and $f'(\pi) = -\pi$. Check: $f'(x) = \sin x + x\cos x$, and at $\pi$ this is $0 - \pi$.
:::

## Reverse mode: pull adjoints backward

Run the program forward and record the trace. Then define the **adjoint** $\bar v_i = \partial f/\partial v_i$, the sensitivity of the *final output* to each intermediate value. Set $\bar v_{\text{out}} = 1$ and sweep backwards in reverse topological order:
$$\bar v_p \mathrel{+}= \bar v_i\,\frac{\partial\phi_i}{\partial v_p}\quad\text{for each parent } p \text{ of } i.$$
In the example: $\bar v_5 = 1$. Then $\bar v_3 = 1$ and $\bar v_4 = 1$. Node $v_4$ contributes $\bar v_1 \mathrel{+}= 1\cdot(-0.416)$. Node $v_3$ contributes $\bar v_1 \mathrel{+}= 1 \cdot 3$ and $\bar v_2 \mathrel{+}= 1\cdot 2$. Result: $\bar v_1 = 2.584$ and $\bar v_2 = 2$, the **whole gradient** from one backward pass.

The $\mathrel{+}=$ is essential. A value used in several places receives the **sum** of the gradients from every use, which is the multivariable chain rule's sum over paths. Overwriting instead of accumulating is the most common bug in hand-written autograd engines.

One backward pass yields one **vector–Jacobian product** $\bar y^\top J$, one row of the Jacobian. So the entire gradient of a scalar loss costs a single backward pass, whatever the value of $n$. This is the **cheap gradient principle**: for a scalar function, the gradient costs at most a small constant times as much as the function itself, about 4 to 5 times in Griewank's analysis and often about 2 to 3 in practice. Backpropagation (Rumelhart, Hinton and Williams, 1986) is reverse-mode AD on a neural network. It is the single most important algorithm in deep learning, and it was discovered several times before 1986, including by Linnainmaa in 1970.

:::pitfall Memory is the price
Reverse mode must keep every intermediate value from the forward pass that a local derivative needs: $v_2$ to differentiate $v_1v_2$, $v_1$ to differentiate $\sin v_1$. For a large network, these stored activations, not the weights, often dominate GPU memory. **Gradient checkpointing** stores only some activations and recomputes the rest during the backward pass. With $\sqrt L$ checkpoints in an $L$-layer network, memory drops from $O(L)$ to $O(\sqrt L)$ for about one extra forward pass of compute.
:::

## Which mode when

For $f:\mathbb R^n\to\mathbb R^m$, the full Jacobian costs about $n$ forward passes or about $m$ reverse passes.

- **Training** has a scalar loss and billions of parameters ($m = 1$, $n$ huge), so reverse mode wins by a factor of $n$.
- **Few inputs, many outputs**, such as the sensitivity of a whole simulated trajectory to 3 physical parameters, favour forward mode, which also needs no stored trace.
- **Mixing modes** gives cheap higher-order quantities. A Hessian–vector product $Hv$ is a forward-mode directional derivative of the reverse-mode gradient ("forward-over-reverse"), at the cost of a few gradients, without ever forming $H$. That's what makes Newton–CG, influence functions and sharpness measurements feasible for large models.

:::check In PyTorch, why does calling `loss.backward()` twice on the same graph raise an error by default, and what does `retain_graph=True` change?
By default the backward pass frees the stored intermediate values as soon as they've been used, to save memory. A second backward pass would need them again. `retain_graph=True` keeps them, at the cost of memory. Separately, gradients *accumulate* into `.grad` across calls, the same `+=` rule as in the adjoint sweep. That's why training loops call `optimizer.zero_grad()` before each step.
:::

## What you have built across DE 103

Linear approximation (module 1), integrals as expectations (module 2), Jacobians and the chain rule (module 3), matrix gradients (module 4), curvature and constrained optimisation (module 5), and now the algorithm that computes all of it automatically. Together these are the mathematical engine of deep learning. Every later course assumes you can derive a gradient by hand, check it numerically, and say what an autodiff system will compute and what it will cost.
