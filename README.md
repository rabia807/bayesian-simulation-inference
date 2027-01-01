[![Bayesian project tests](https://github.com/rabia807/bayesian-simulation-inference/actions/workflows/bayesian-tests.yml/badge.svg?branch=main)](https://github.com/rabia807/bayesian-simulation-inference/actions/workflows/bayesian-tests.yml)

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
- Posterior estimation and diagnostic visualizations
- Recording run metrics and training history for inspection

## Technology

Python, NumPy, PyTorch, and Matplotlib. Exact dependencies are listed in `requirements.txt`.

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

The run writes:

- `results/training_loss.png`
- `results/posterior_estimate.png`
- `results/metrics.json`

## Example run

The committed example metrics record a run with 12,000 training simulations, 80 observations per simulated dataset, 35 epochs, and a fixed seed. For one test dataset with known parameters `mu = 1.25` and `sigma = 0.65`, the saved posterior means are approximately `mu = 1.255` and `sigma = 0.731`.

This is one illustrative test case, not evidence of calibration or reliable performance across all possible datasets. Broader evaluation should use repeated simulations, posterior coverage checks, calibration diagnostics, and comparison with a suitable baseline.

## Run tests

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

The test suite checks prior sampling bounds and reproducibility, simulation output shapes, summary-feature output, posterior-network output dimensions, and differentiability of the Gaussian negative log-likelihood. GitHub Actions runs these tests on relevant pushes and pull requests.

## Data and reproducibility

The `data/` directory contains inspectable synthetic CSV examples and archived simulation exports. See [data/README.md](data/README.md) and [data/full/README.md](data/full/README.md) for file descriptions and provenance.

The training pipeline in `main.py` generates its training simulations in memory using a fixed seed; it does not load the archived CSV files. This keeps the training run reproducible from the simulator code while allowing the committed CSVs to be inspected independently.

## Project structure

```text
bayesian-simulation-inference/
├── data/
│   ├── simulated_dataset_sample.csv
│   └── full/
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

This is a compact educational example, not a general-purpose posterior sampler. The diagonal Gaussian approximation can fail to represent posterior skewness or dependence between parameters. Results should be assessed with diagnostics and comparison to a suitable baseline before applying the approach to a substantive scientific problem.

## Suggested extensions

1. Compare the neural approximation with a grid-based posterior for a single dataset.
2. Evaluate posterior coverage and calibration across repeated simulations.
3. Explore sensitivity to prior ranges and simulation budget.
4. Investigate richer posterior families that can represent parameter dependence.
5. Replace the Gaussian simulator with a more complex stochastic model.

## Author

Rabia Bashir — M.Phil. Statistics | Bayesian Modelling & Statistical Computing

[GitHub profile](https://github.com/rabia807)
