## Reasoning over time

Many problems have a hidden state that evolves over time and is observed only through noisy measurements: a robot's position, a speaker's phonemes, a patient's condition, a stock's volatility, the topic of a conversation. **Dynamic Bayesian networks** model this with a repeating structure: a hidden state $X_t$ that depends on $X_{t-1}$ (the **transition model**), and an observation $E_t$ that depends on $X_t$ (the **sensor model**). Two assumptions make it tractable: the **Markov assumption** (the state at $t$ depends on the past only through $X_{t-1}$) and **stationarity** (the models don't change with $t$).

Four inference tasks recur:

- **Filtering**: $P(X_t\mid e_{1:t})$, the belief state now, given everything so far. This is what a robot or a tracker needs.
- **Prediction**: $P(X_{t+k}\mid e_{1:t})$ for $k > 0$.
- **Smoothing**: $P(X_k\mid e_{1:t})$ for $k < t$, a better estimate of a past state using later evidence.
- **Most likely explanation**: $\arg\max_{x_{1:t}}P(x_{1:t}\mid e_{1:t})$, the Viterbi path (DE 203).

## Hidden Markov models and the forward algorithm

When the state is a single discrete variable with $S$ values, the model is a **hidden Markov model** with initial distribution $\pi$, transition matrix $A_{ij} = P(X_t = j\mid X_{t-1} = i)$ and emission matrix $B_{jk} = P(E_t = k\mid X_t = j)$. Filtering is a recursion: predict with the transition model, then update with the evidence and renormalise,
$$f_t(j) = P(X_t = j\mid e_{1:t})\propto B_{j,e_t}\sum_if_{t-1}(i)A_{ij}.$$
In matrix form, $f_t\propto(f_{t-1}A)\odot B_{:,e_t}$. Each step costs $O(S^2)$, and the cost per step does not grow with $t$: that is what makes **online** tracking possible.

**Smoothing** adds a backward pass. Define $b_t(i) = P(e_{t+1:T}\mid X_t = i)$, computed from the end: $b_T = 1$ and $b_t(i) = \sum_jA_{ij}B_{j,e_{t+1}}b_{t+1}(j)$. Then $P(X_t\mid e_{1:T})\propto f_t\odot b_t$. This **forward–backward algorithm** is belief propagation on a chain (module 2), and it is the E-step of the Baum–Welch algorithm that trains HMMs (module 5).

:::pitfall Underflow, again
The unnormalised forward quantity $\alpha_t(j) = P(e_{1:t}, X_t = j)$ shrinks geometrically with $t$ and underflows within a few hundred steps. Normalise at every step and keep the normalisers $c_t = P(e_t\mid e_{1:t-1})$: their logarithms sum to the log-likelihood, $\log P(e_{1:T}) = \sum_t\log c_t$. Scale the backward messages by the same $c_t$. The lab's 5,000-step test fails without this.
:::

## Kalman filters

When the state is continuous and the models are **linear with Gaussian noise**, the belief state stays Gaussian forever, and filtering reduces to updating a mean and a covariance. In one dimension, with a random-walk transition $x_t = x_{t-1} + w_t$, $w_t\sim\mathcal N(0, q)$, and observation $z_t = x_t + v_t$, $v_t\sim\mathcal N(0, r)$:

1. **Predict:** $\mu^- = \mu$, $P^- = P + q$. Uncertainty grows.
2. **Update:** with the **Kalman gain** $K = P^-/(P^- + r)$, set $\mu = \mu^- + K(z_t - \mu^-)$ and $P = (1 - K)P^-$. Uncertainty shrinks.

The gain is a precision-weighted compromise: if the prediction is uncertain ($P^-\gg r$), $K\approx1$ and the filter trusts the measurement; if the sensor is noisy ($r\gg P^-$), $K\approx0$ and it trusts the prediction. The update is exactly Bayes' rule for a Gaussian prior and a Gaussian likelihood (DE 104's conjugate update). The variance recursion doesn't depend on the data and converges to a fixed point: the steady-state predicted variance solves $P^2 - qP - qr = 0$.

Kalman's 1960 filter navigated the Apollo spacecraft and is in every GPS receiver, phone and autopilot. Nonlinear systems use the extended or unscented Kalman filter, which linearise around the current estimate.

:::check In the update step, what happens to the posterior variance if $r\to0$? If $r\to\infty$?
As $r\to0$ (a perfect sensor), $K\to1$ and $P\to0$: the state is known exactly. As $r\to\infty$, $K\to0$ and $P = P^-$: the measurement is ignored, and uncertainty grows by $q$ every step.
:::

## Particle filters

For nonlinear, non-Gaussian models, represent the belief by a cloud of $N$ samples, **particles**. Each step:

1. **Propagate** each particle through the transition model (sample its next state).
2. **Weight** each particle by the likelihood of the new observation, $P(e_t\mid x_t^{(i)})$.
3. **Resample** $N$ particles with probability proportional to their weights.

This is likelihood weighting (module 3) made sequential, and resampling is what prevents the weight degeneracy that plagues plain importance sampling over long sequences: particles in unlikely regions die out, and those in likely regions multiply. Particle filters localise robots (Monte Carlo localisation, Thrun, Burgard and Fox's *Probabilistic Robotics*), track objects in video, and estimate hidden states in epidemiology and finance. With linear-Gaussian models, they converge to the Kalman filter's answer as $N$ grows, which is how the lab checks your implementation.

:::example Why resampling matters
Without resampling, after $t$ steps each particle's weight is a product of $t$ likelihoods. These products spread out exponentially, and within a few dozen steps one particle carries nearly all the weight: the effective sample size collapses to 1. Resampling resets the weights to uniform at each step, at the cost of some sample diversity, which is why particle filters for slowly mixing systems add small "jitter" moves after resampling.
:::

## From HMMs to sequence models

HMMs and Kalman filters were the standard sequence models for decades, in speech recognition until about 2012 and in tracking still today. Recurrent neural networks replaced the fixed transition matrix with a learned nonlinear update, and **state-space models** such as S4 and Mamba, current alternatives to transformers for long sequences, are linear dynamical systems at heart: the same recursion as the Kalman filter's predict step, computed in parallel with the scan algorithm.

## In the lab

You will implement the scaled forward–backward algorithm, checked against enumeration over every state path and run on 5,000 steps, a one-dimensional Kalman filter whose variance must reach the analytic fixed point, and a particle filter that must track the Kalman filter's mean.
