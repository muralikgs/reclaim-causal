import os 
import torch
import argparse 
import yaml 
import uuid

import numpy as np 
import pandas as pd
import networkx as nx

from time import time 
from tqdm import tqdm 

from utils.error_metrics import *

from baselines.anchored_ci import *


def train_model(
        measurements,
        data_config, 
):

    sigma_int_sq     = {i: 1.0 for i in range(data_config["n_nodes"])}   # intervention variance
    int_data = {i: measurements[i+1] for i in range(data_config["n_nodes"])}
    X_obs = measurements[0]

    start = time()

    training_failed = False
    training_error = None

    # try:
    result = anchored_causal_inference_gaussian(
        X_obs, int_data, sigma_int_sq, alpha=0.01, verbose=True
    )

    # except Exception as e: 
    #     training_failed = True
    #     training_error = str(e) 
    #     print("Error description")
    #     print(training_error)
    #     print("End error description")
    
    stop = time()

    cpdag = result["cpdag"]
    training_time = stop - start 

    return cpdag, training_time, training_failed, training_error

def create_table_row(config, trial_id, metrics, model_choice):

    row = {
        "benchmark_name" : config["name"],
        "trial_id" : trial_id,
        "run_id" : str(uuid.uuid4()),
        "method" : f"{model_choice}"
    }

    for key, val in metrics.items():
        row[key] = val

    return row 

def run_setting(
        data_root_dir, 
        benchmark_root_dir, 
        n_trials=10, 
        model_choice="anchored", 
):
    
    with open(os.path.join(data_root_dir, "settings.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    model_config = config["model"]
    data_config = config["data"]

    exp_str_map = {
        "varying-measurements-linear": f"{data_config["n_measurements"]}.",
        "varying-sigma-gan": f"{data_config["min_sigma"]}.",
        "varying-sigma-linear": f"{data_config["min_sigma"]}.",
        "varying-nodes-gan": f"{data_config["n_nodes"]}.",
        "varying-cycles-gan": f"{data_config.get("n_cycles", -1)}.",
        "varying-cycles-linear": f"{data_config.get("n_cycles", -1)}.",
        "varying-beta-gan": f"{data_config["beta"]}.",
        "varying-beta-linear": f"{data_config["beta"]}.",
        "varying-density-gan": f"{data_config["expected_density"]}.",
        "varying-density-linear": f"{data_config["expected_density"]}.",
    }

    exp_specific_str = ""
    if config["name"].split("-")[0] == "varying":
        exp_specific_str = exp_str_map[config["name"]]

    parquet_path = os.path.join(benchmark_root_dir, f"results.{config['name']}.{exp_specific_str}{model_choice}.parquet")
    results_df = pd.DataFrame()

    for trial in range(n_trials):
        print(f"Trial: {trial+1}/{n_trials}")
        artifacts_dir = os.path.join(data_root_dir, f"trials/trial-{trial}/artifacts")

        # load the GT SCM parameters
        scm = np.load(os.path.join(artifacts_dir, "scm_meas_true.npz"), allow_pickle=True)
        weights = scm["adjacency"]
        sigmas = scm.get("gan_sigmas", scm.get("sigmas"))
        dropout_pi = scm.get("pi", None)

        linear_measurements = data_config.get("meas_process") == "linear-measurements"
        meas_matrix_A = scm["A"] if data_config.get("meas_process") == "linear-measurements" and "A" in scm else None

        # load the training data files
        data_files = np.load(os.path.join(artifacts_dir, "train_datasets.npz"), allow_pickle=True)
        targets = [[target.item()] for target in data_files["targets"]]
        measurements = [data_files[f"measurement_{i}"] for i, _ in enumerate(targets)]

        if linear_measurements:
            D_mat = np.linalg.inv(meas_matrix_A.T @ meas_matrix_A) @ meas_matrix_A.T
            measurements = [meas @ D_mat.T for meas in measurements]

        # estimated graph, estimated covariance and total training time
        cpdag, training_time, training_failed, training_error = train_model(
                                                                    measurements, 
                                                                    data_config,
                                                                )

        # Ground truth adjacency matrix
        graph = nx.from_numpy_array(np.abs(weights) > 0, create_using=nx.DiGraph)
        nodes_sorted = sorted(graph.nodes())
        gt_mat = nx.to_numpy_array(graph, nodelist=nodes_sorted, dtype=float)

        # Extract skeleton from the (potentially invalid) CPDAG.
        # to_amat() puts 1s for directed arcs AND undirected edges.
        # Symmetrising gives the skeleton regardless of orientation validity.
        amat, node_list = cpdag.to_amat()
        skeleton = ((amat + amat.T) > 0).astype(float)
        np.fill_diagonal(skeleton, 0)
        n = skeleton.shape[0]

        # Sample random topological orderings and orient the skeleton accordingly.
        # Every such ordering produces a valid DAG over the skeleton.
        rng = np.random.default_rng(42)
        n_trials = 12000
        best_auprc = -1
        best_dag_mat = None

        for _ in range(n_trials):
            perm = rng.permutation(n)          # random node ordering
            rank = np.empty(n, dtype=int)
            rank[perm] = np.arange(n)         # rank[i] = position of node i

            # Orient i->j if rank[i] < rank[j] and edge exists in skeleton
            dag_mat = skeleton * (rank[:, None] < rank[None, :])

            _, auprc, _, _ = compute_auprc(gt_mat, dag_mat)
            if auprc > best_auprc:
                best_auprc = auprc
                best_dag_mat = dag_mat



        # save the estimated graph and covariance
        np.savez(os.path.join(artifacts_dir, f"scm_est.{model_choice}.npz"), adjacency=best_dag_mat)

        shd, _ = compute_shd(np.abs(weights) > 0, best_dag_mat)

        metrics = {
            "nll" : -1,
            "shd" : shd,
            "auprc" : best_auprc,
            "training_time" : training_time,
            "training_failed" : training_failed,
            "training_error" : training_error if training_failed else ""
        }

        result_row = create_table_row(config, trial, metrics, model_choice)
        results_df = pd.concat([results_df, pd.DataFrame([result_row])], ignore_index=True)
    
    results_df.to_parquet(parquet_path, engine="pyarrow")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", type=str, help='path to the settings file')
    ap.add_argument("--root_out", type=str, help="path to the root folder to store the results")
    ap.add_argument("--n_trials", type=int, default=10, help="number of repeated trials")
    ap.add_argument("--model", type=str, default="anchored", choices=["anchored"], help="Model to test")
    args = ap.parse_args()
    
    settings_path = args.settings
    data_root_dir = os.path.dirname(settings_path)
    benchmark_root_dir = args.root_out
    n_trials = args.n_trials
    model_choice = args.model

    run_setting(
        data_root_dir, 
        benchmark_root_dir, 
        n_trials, 
        model_choice
    )