# Batch vs Stochastic vs Mini-Batch Gradient Descent

An empirical comparison of gradient descent variants (batch, stochastic and mini-batch) on 145,362 hours of US grid demand data, measured against the exact least-squares solution.

---

## The question

Batch, stochastic and mini-batch gradient descent are usually taught as three
algorithms. Are they three different algorithms? And which one shall we actually use?

---

## Setup

- **Data:** PJM East hourly based energy demand comprising of 145,362 rows, Date: 2002–2018
- **Features (10):** Cyclical sin/cos encodings of hour, day of week, month and
  day of year, plus `is_weekend` and a year trend
- **Split:** Chronological 80/20 split was never shuffled, since this is a time series
- **Scaling:** Both features and target are standardised

**Why cyclical encoding?** Passing `hour` as 0–23 tells the model that 11pm and
midnight are 23 units apart from each other. Encoding each cycle based on sin/cos pair places the hours on a circle, thus, adjacency is preserved.

**Why standardise the target?** Raw demand runs between 14,500 to 62,000 MW, so squared
errors is going to land at hundreds of millions and gradients will explode. Standardised,
a loss of 1.0 means **predicting the mean**, hence, MSE will be directly read as 1 − R².

---

## The benchmark

With only 11 columns, the closed-form least-squares solution is instant:

    theta_opt = np.linalg.solve(X.T @ X, X.T @ y)

This gives **MSE = 0.618268** which is our true floor. Every result given below is reported as a *gap from optimal* rather than a raw loss, which simply turns "the loss went down" into *this variant got within 7.6 × 10⁻⁵ of the best possible answer*.

---

## Results

All the variants are trained on identical data and are measured against the closed-form
least-squares optimum (MSE = 0.618268 on standardised targets).

| Variant | Learning rate | Final loss | Gap from optimal | Time |
|---|---|---|---|---|
| Batch | 0.1 | 0.61900 | 7.3 × 10⁻⁴ | 4.37s |
| Mini-batch (32) | 0.01 | 0.62334 | 5.1 × 10⁻³ | 1.15s |
| **Mini-batch (32) + decay** | **0.01, decay = 1.0** | **0.61834** | **7.6 × 10⁻⁵** | **1.69s** |
| SGD | 0.001 | 0.62673 | 8.5 × 10⁻³ | 3.04s |

*All the timings are single-machine and vary by roughly ±40% between runs — the two
mini-batch configurations do identical work, and measured 1.15s and 1.69s.
Treat the ordering as meaningful and the exact values as approximate.*

---

## Findings

1. **They're one algorithm, not three**
The entire implementation of this project is based on a single function, the batch size remained as the only difference batch_size = n for batch, = 1 for stochastic and = 32 for mini-batch. This alone made the rest of the comparison looks obvious.

2. **Smaller batches need smaller learning rates**
At **learning rate = 0.1**, batch got converged, mini-batch decreased to **0.7365**, Stochastic overflowed to **NaN**. Here comes the mechanism where the gradient variance scales like 1/m, so a step size tuned for a near-exact gradient overshoots when the gradient comes from one sample, and these overshoots are, thus, gets compounded. The RuntimeWarnings coming up while running the code acted like a strong evidence for this.

3. **Epochs are bookkeeping; seconds are cost**
Stochastic converged in 3 epochs vs batch got converged in 200 epochs, so per-epoch it looks dominant over batch. But one Stochastic epoch stands for 116,289 updates meanwhile one batch epoch stands for a single update. On the wall-clock axis, stochastic came third. This is reason why the left and right panels of the convergence figure tell opposite stories to each other.

4. **Constant learning rates hit a noise floor — decay removes it**
Constant learning rate of mini-batch oscillated between **2×10⁻³** and **2×10⁻²** and it never really settled. The reason is with a fixed step size, the update stays roughly constant regardless of proximity to the optimum, so you basically orbit a ball whose radius is set by learning rate × noise. Then decay = 1.0 shrank the step 20× over training and the gap fell to **7.6×10⁻⁵**, beating batch by 10×. This is why every real training loop uses a schedule.

---

## Figures

![Convergence per epoch and per second](images/convergence_comparison.png)
*The same three runs on two axes. Per epoch, Stochastic looks dominant among all. Per second,
mini-batch wins in comparison to others. Epochs are bookkeeping with seconds being the cost.*

![Distance from the optimum](images/gap_to_optimal.png)
*Gap from optimal on a log scale. Batch descends smoothly and keeps on improving furthermore;
the noisy variants arrive faster but cannot refine.*

![Learning-rate decay](images/decay_effect.png)
*Constant learning rate oscillates along a noise floor. Decaying it means removing
the floor and the run settles 40× closer to the optimum.*

---

## Limitations

- **No temperature data.** The demand is primarily by weather, so time
  features alone caps R² score at roughly 0.38. This project measures only the optimisers,
  not the forecast quality.
- **Pure-Python batch loops** penalise Stochastic heavily with 116,289 iterations per
  epoch at normal interpreter speed. A vectorised implementation would narrow the
  wall-clock gap, though it doesn't narrow the noise-floor result.
- **Single-machine timings** vary by roughly ±40% between runs.

---

## Reproduce

    pip install -r requirements.txt
    # place PJM data in dataset/raw/
    # run notebooks/eda.ipynb top to bottom

---

## Structure

    dataset/raw/          source data
    notebooks/eda.ipynb   full analysis
    images/               figures
    README.md
    requirements.txt
    
---
