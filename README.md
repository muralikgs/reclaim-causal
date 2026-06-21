# RECLAIM: Cyclic Causal Discovery Amid Measurement Noise

This repository contains the code base for RECLAIM a differentiable framework for learning cyclic causal graphs *under the presence of Gaussian measurement noise*.

## Requirements

`uv` was used to maintain the project. The dependencies can be found in the `pyproject.toml` file. Instructions for installing `uv` can be found [here](https://docs.astral.sh/uv/getting-started/installation/#pypi). After clong the project, run the following command to install all the necessary python dependencies.  
```shell
uv sync
```

## Running RECLAIM

Testing code for running RECLAIM can be found at the `notebooks` folder. The folder contains the following notebook. 

`model-testing.ipynb` - contains instructions and code to test RECLAIM on synthetic data sets. 

To set up the ablations studies conducted in the paper, follow the steps below: 

1. Create a data folder to store the generated data. 
    ```shell
    mkdir data
    ```

2. The code to generate the settings files for the ablation experiments are located in the `benchmarks/gen_settings` folder. The codes for settings file for the appendix can be found in the folder `benchmarks/gen_app_settings`. For instance, in order to generate the settings file for ablation with respect to varying noise variance for Gaussian additive noise setting, run the following command: 
    ```shell
    uv run python -m benchmarks.gen_settings.varying-sigma-gan --outdir data
    ```
    This creates a new folder `data/varying-sigma-gan` containing subfloders `data/varying-sigma-gan/min_sigma_{i}`, where `i` varies between 0.1 and 0.9. Each subfolder contains the corresponding `settings.yaml` file for the experiment. 

2. Data for the ablation experiment can be generated as follows: 
    ```shell
    uv run python -m benchmarks.gen_benchmark_dataset --benchmark data/varying-sigma-gan
    ```
    This would then generate the data for all the settings files within `data/varying-sigma-gan`.

3. Run RECLAIM on the data (below we show the command for `min_sigma_0.3`):
    ```shell
    uv run python -m benchmarks.run_benchmark_per_setting --settings data/varying-sigma-gan/min_sigma_0.3 --root_out results --n_trials 10 --model reclaim
    ```
    Here we assume that the folder `results` is present. If not, it can be created using `mkdir results` command. Upon completion of the experiment, a results file with a `.parquet` extension, containing the error metrics, is created and stored in the `results` directory. 
