# Bayesian Simulation-Based Inference with Neural Networks

A runnable educational project demonstrating amortized simulation-based inference (SBI). A simulator generates datasets from a prior distribution, then a neural network learns an approximation to the posterior distribution of unknown parameters in a Gaussian data-generating process.

## Statistical model

For observations:

```math
x_i \sim \mathcal{N}(\mu, \sigma^2)
```

The prior is:

- `mu ~ Uniform(-3, 3)`
- `log(sigma) ~ Uniform(log(0.2), log(2))`

The network receives summary features (sample mean, log sample standard deviation, and standardized quantiles) and predicts a diagonal Gaussian approximation to the posterior over `(mu, log(sigma))`.

## What this project demonstrates

- Simulation from a specified generative model
- Prior specification and synthetic data generation
- Feature construction from simulated observations
- Neural-network training for posterior approximation
- Posterior estimation and generated diagnostic outputs

## Technology

Python, NumPy, PyTorch, and Matplotlib. The exact dependencies are listed in `requirements.txt`.

## Run locally

```bash
git clone https://github.com/rabia807/bayesian-simulation-inference.git
cd bayesian-simulation-inference
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and run:

```bash
pip install -r requirements.txt
python main.py
```

The run writes the following outputs:

- `results/training_loss.png`
- `results/posterior_estimate.png`
- `results/metrics.json`

## Project structure

```text
bayesian-simulation-inference/
├── src/
│   ├── simulation.py
│   ├── features.py
│   ├── model.py
│   ├── train.py
│   └── inference.py
├── results/
├── main.py
├── requirements.txt
└── README.md
```

## Important limitations

This is a compact educational example, not a general-purpose posterior sampler. The diagonal Gaussian approximation can fail to represent posterior skewness or dependence between parameters. Its results should be assessed with diagnostics and comparison to a suitable baseline before applying the approach to a substantive scientific problem.

## Suggested extensions

1. Compare the neural approximation with a grid-based posterior for a single dataset.
2. Evaluate posterior coverage and calibration across repeated simulations.
3. Explore sensitivity to prior ranges and simulation budget.
4. Investigate richer posterior families that can represent parameter dependence.
5. Replace the Gaussian simulator with a more complex stochastic model.

## Reproducibility

The example uses fixed random seeds. CPU execution is supported, and CUDA is used automatically when available.

## Author

Rabia Bashir — M.Phil. Statistics | Bayesian Modelling & Statistical Computing

[GitHub profile](https://github.com/rabia807)
