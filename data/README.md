# Dataset files

This folder contains a compact sample dataset and additional generated simulation exports.

- `simulated_dataset_sample.csv` is a small example file for inspecting the dataset schema.
- `full/` contains a separately generated 12,000-simulation dataset split into CSV shards. See [the full dataset notes](full/README.md) for its structure and provenance.
- The training pipeline in `main.py` generates its own training simulations in memory using the configured random seed. It does not load the CSV files in this folder.

Each row in the sample file represents one simulated dataset and includes:

- `simulation_id`: row identifier
- `mu`: sampled mean parameter
- `log_sigma`: sampled log standard deviation
- `sigma`: standard deviation on its original scale
- `x1` through `x80`: the 80 simulated observations

The CSV archives are retained as inspectable data artifacts; the training script remains reproducible from the simulator code and fixed seed.
