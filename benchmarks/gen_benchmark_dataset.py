import numpy as np 
import os 
import yaml 
import argparse 
import random 

from tqdm import tqdm 

from data_generation.graph import DirectedGraphGenerator, cyclic_graph_generator
from data_generation.structural_models import SEM
from data_generation.measurements import *

def generate_sem(
        n_nodes=10,
        expected_density=1,
        tot_confounders=4,
        noise_scale=0.5,
        enforce_dag=False,
        contractive=True,
        confounders=False,
        n_cycles=-1,
    ) -> SEM:

    if n_cycles < 0:
    # Generating the graph for the given specs
        graph_gen = DirectedGraphGenerator(nodes=n_nodes, expected_density=expected_density, enforce_dag=enforce_dag)
        graph = graph_gen()
    else:
        graph = cyclic_graph_generator(
            n_nodes=n_nodes, 
            expected_density=expected_density,
            num_cycles=n_cycles
        )

    sem = SEM(
        graph=graph,
        contractive=contractive,
        confounders=confounders,
        off_diag_nonzeros=tot_confounders,
        noise_scale=noise_scale,
        anm=True
        )

    return sem

def generate_data_from_config(config):

    # print(config["name"])
    data_config = config["data"]
    sem = generate_sem(
        n_nodes = data_config["n_nodes"],
        expected_density=data_config["expected_density"],
        enforce_dag=data_config["enforce_dag"], 
        contractive=True,
        n_cycles=data_config.get("n_cycles", -1) # -1 implies the number of cycles is randomly set
    )

    n_interventions = data_config["n_nodes"] if data_config["n_inters"] == -1 else data_config["n_inters"]

    intervention_sets = [[None]] + [[i-1] for i in range(1, n_interventions+1)]

    datasets = []
    for targets in intervention_sets:
        datasets.append(
            sem.generateData(
                n_samples=data_config["samples_per_inter"],
                intervention_set=targets, 
                beta_given=True,
                beta=data_config["beta"],
                fixed_intervention=data_config.get("fixed_intervention", False)
            )
        )

    max_targets = data_config["max_val_target_size"]
    min_targets = data_config["min_val_target_size"]

    val_targets = []
    val_datasets = []
    for _ in range(data_config["val_n_inters"]): # here we set the number of experiments to 5 for validation data
        
        # randomly pick interventional targets within [min_targets, max_targets]
        n_targets = np.random.randint(min_targets, max_targets+1, 1)
        target_set = np.random.choice(data_config["n_nodes"], n_targets, replace=False)
        val_targets.append(target_set)

        # generate the dataset given the interventional targets
        val_datasets.append(
            sem.generateData(
                n_samples=data_config["val_samples_per_inter"],
                intervention_set=target_set,
                beta_given=True, 
                beta=data_config["beta"],
                fixed_intervention=data_config.get("fixed_intervention", False)
            )
        )

    if data_config.get("meas_process", "gan") == "gan":
        n_drop_nodes = data_config["n_nodes"]
        meas_proc = GANProcess(
            n_nodes=data_config["n_nodes"],
            max_sigma=data_config["max_sigma"],
            min_sigma=data_config["min_sigma"]
        )

    else:
        n_drop_nodes = data_config["n_measurements"]
        meas_proc = linearMeasurements(
            n_nodes=data_config["n_nodes"],
            n_measurements=data_config["n_measurements"],
            min_sigma=data_config["min_sigma"],
            max_sigma=data_config["max_sigma"], 
            binary_matrix=data_config.get("binary_matrix", False)
        )

    meas_proc_params = {"sigmas": meas_proc.sigmas}
    if data_config.get("meas_process", "gan") == "linear-measurements":
        meas_proc_params["A"] = meas_proc.A 

    if data_config.get("dropout", False):
        meas_proc = Dropout(n_nodes=n_drop_nodes, added_noise=meas_proc)
        meas_proc_params["pi"] = meas_proc.pi 

    measurements = list()
    for X in datasets:
        measurements.append(meas_proc.generateMeasurementFromX(X))
    
    val_measurements = list()
    for X in val_datasets:
        val_measurements.append(meas_proc.generateMeasurementFromX(X))

    return (intervention_sets, datasets, measurements), (val_targets, val_datasets, val_measurements), sem.weights, meas_proc_params


def main(benchmark_root, n_trials=10, seed=2026):
    
    # set the random seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)

    # Walk through the directory tree and identify the folders containing 
    # settings.yaml files
    benchmark_root = os.path.abspath(benchmark_root)
    if not os.path.isdir(benchmark_root):
        raise FileNotFoundError(f"Benchmark root '{benchmark_root}' does not exist")

    settings_dirs = []
    for current_dir, _, files in os.walk(benchmark_root):
        if "settings.yaml" in files:
            settings_dirs.append(current_dir)  

    for directory in tqdm(settings_dirs):
        
        settings_path = os.path.join(directory, "settings.yaml")
        parent_dir = os.path.dirname(settings_path)
        with open(settings_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        for trial in range(n_trials):
            trial_dir = os.path.join(parent_dir, f"trials/trial-{trial}")
            train_data, val_data, adj_mat, meas_params = generate_data_from_config(config)

            # check if the trial directory exists
            if not os.path.exists(trial_dir+"/artifacts"):
                os.makedirs(trial_dir+"/artifacts")
            
            # SCM-Measurement Process parameters
            np.savez(
                os.path.join(trial_dir, "artifacts/scm_meas_true.npz"),
                adjacency=adj_mat, 
                **meas_params
            )

            # train datasets
            intervention_sets, datasets, measurements = train_data
            data_maps = {}
            for i, data in enumerate(datasets):
                data_maps[f"data_{i}"] = data
                data_maps[f"measurement_{i}"] = measurements[i]

            np.savez(
                os.path.join(trial_dir, "artifacts/train_datasets"),
                targets=intervention_sets, 
                **data_maps
            )

            # validation datasets
            val_targets, val_datasets, val_measurements = val_data
            data_maps = {}
            for i, data in enumerate(val_datasets):
                data_maps[f"data_{i}"] = data
                data_maps[f"measurement_{i}"] = val_measurements[i]

            np.savez(
                os.path.join(trial_dir, "artifacts/val_datasets"),
                targets=val_targets, 
                **data_maps
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=str, help='root directory of benchmark data')
    ap.add_argument("--n_trials", type=int, default=10, help="number of repeats")
    ap.add_argument("--seed", type=int, default=2026, help="Set the value of seed for repeatability")
    
    args = ap.parse_args()

    benchmark_root = args.benchmark
    n_trials = args.n_trials
    seed = args.seed

    main(benchmark_root, n_trials, seed)
    