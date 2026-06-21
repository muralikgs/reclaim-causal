import os 
import torch
import argparse 
import yaml 
import uuid

import numpy as np 
import pandas as pd
import pytorch_lightning as pl

from time import time 
from tqdm import tqdm 

from pytorch_lightning.loggers import WandbLogger

from utils.error_metrics import *

from data_generation.simulation_data import InterventionDataset, plDataModule

from models.measurement_process.decoder import exactMeasurementChannel, linearMeasurementExact, variationalDecoder
from models.measurement_process.encoder import Encoder
from models.helper.functions import gumbelSoftMLP
from models.nodags.resblock import iResBlock
from models.pl_models.noisycd_exact import RECLAIM_exact
from models.pl_models.noisycd import RECLAIM

def initialize_model(
        data_config,
        model_config,
        measurements,
        targets,
        gan_sigmas,
        weights,
        sample_method="langevin",
        model_choice='reclaim_exact',
        exact_mode="estimate_std",
        meas_matrix_A=None,
        dropout_pi=None
):
    """
    meas_matrix_A: optional numpy array; required when data_config["meas_process"] == "linear-measurements".
    """
    # causal mechanism
    func = gumbelSoftMLP(
        n_nodes=data_config["n_nodes"],
        lip_constant=model_config["lip_constant"],
        activation=model_config["activation"]
    )

    # NODAGS-Flow model
    nodags = iResBlock(
        func=func,
        n_power_series=model_config["n_power_series"],
        confounders=data_config["confounders"]
    )

    meas_process = data_config.get("meas_process", "gan")
    use_linear = meas_process == "linear-measurements" and meas_matrix_A is not None
    
    linear_measurement_system = False
    if use_linear: 
        linear_measurement_system = True

    if model_choice == "reclaim_exact":
        
        if use_linear:
            if exact_mode == "learn_std":
                meas_proc = linearMeasurementExact(A=meas_matrix_A, learn_std=True)
            elif exact_mode == "true_std":
                meas_proc = linearMeasurementExact(A=meas_matrix_A, learn_std=False)
                meas_proc.log_std = torch.log(torch.tensor(gan_sigmas, dtype=torch.float, device=meas_proc.log_std.device))
            elif exact_mode == "estimate_std":
                meas_proc = linearMeasurementExact(A=meas_matrix_A, learn_std=False)
                extra_meas_ratio = model_config.get("extra_meas_ratio", 2.0)
                meas_proc.construct_T_matrix(extra_meas_ratio=extra_meas_ratio)
                meas_proc.fit_std(
                    measurements, targets,
                    int_std=1.0,
                    fixed_intervention=data_config.get("fixed_intervention", False),
                    mu=model_config.get("mu", 0.01)
                )
        else:
            if exact_mode == "learn_std":
                meas_proc = exactMeasurementChannel(n_nodes=data_config["n_nodes"], learn_std=True)
            elif exact_mode == "true_std":
                meas_proc = exactMeasurementChannel(n_nodes=data_config["n_nodes"], learn_std=False)
                meas_proc.log_std = torch.log(torch.tensor(gan_sigmas, dtype=torch.float, device=meas_proc.log_std.device))
            elif exact_mode == "estimate_std":
                meas_proc = exactMeasurementChannel(n_nodes=data_config["n_nodes"], learn_std=False)
                meas_proc.fit_std(measurements, targets, fixed_intervention=data_config.get('fixed_intervention', False), mu=model_config.get("mu", 0.01))
        
        if data_config.get("dropout", False):
            meas_proc.pi = torch.tensor(dropout_pi, dtype=torch.float, device=meas_proc.log_std.device)

        model = RECLAIM_exact(
            scm=nodags,
            meas_process=meas_proc,
            lr=model_config["lr"],
            lambda_c=model_config["lambda_c"],
            confounders=data_config["confounders"],
            rho=model_config["rho"],
            glasso_iters=model_config["glasso_iters"],
            true_graph=torch.tensor(np.abs(weights) > 0, dtype=torch.float, device=meas_proc.log_std.device),
            mat_thresh=model_config["mat_thresh"],
            min_accept_factor=model_config["min_accept_factor"],
            n_steps=model_config["n_steps"],
            langevin_step_size=model_config.get("langevin_step_size", 1e-2),
            sir_num_particles=model_config["sir_num_particles"],
            sampling_type=sample_method,
            linear_measurement_system=linear_measurement_system,
        )
    
    elif model_choice == "reclaim":
        meas_proc = variationalDecoder(
            n_nodes=data_config["n_nodes"],
            n_measurements=data_config["n_measurements"],
            n_layers=model_config["var_decoder_n_layers"],
            hidden_dim=model_config["var_decoder_hidden_dim"]
        )
        encoder = Encoder(
            n_nodes=data_config["n_nodes"],
            n_measurements=data_config["n_measurements"],
            n_layers=model_config["var_encoder_n_layers"],
            hidden_dim=model_config["var_encoder_hidden_dim"]
        )

        model = RECLAIM(
            scm=nodags, 
            meas_process=meas_proc,
            encoder=encoder,
            lr=model_config["lr"],
            lambda_c=model_config["lambda_c"],
            confounders=data_config["confounders"],
            rho=model_config["rho"],
            glasso_iters=model_config["glasso_iters"],
            true_graph=torch.tensor(np.abs(weights) > 0, dtype=torch.float, device=meas_proc.log_std.device),
            mat_thresh=model_config["mat_thresh"],
        )
    
    elif model_choice == "nodags":

        device = func.layers.layer0[0].weight.device

        D = None 
        if meas_matrix_A is not None:
            D = np.linalg.inv(meas_matrix_A.T @ meas_matrix_A) @ meas_matrix_A.T
            D = torch.tensor(D, dtype=torch.float, device=device)
        
        model = RECLAIM_exact(
            scm=nodags,
            meas_process=None,
            D_mat=D,
            # lr=model_config["lr"],
            lr=1e-2,
            lambda_c=model_config["lambda_c"],
            confounders=data_config["confounders"],
            rho=model_config["rho"],
            glasso_iters=model_config["glasso_iters"],
            true_graph=torch.tensor(np.abs(weights) > 0, dtype=torch.float, device=device),
            mat_thresh=model_config["mat_thresh"],
            linear_measurement_system=linear_measurement_system,
            noisy=False
        )

    return model

def train_model(
        model: 'RECLAIM | RECLAIM_exact',
        full_data,
        model_params,
        model_choice="reclaim_exact",
        sample_method="langevin",
        exact_mode="estimate_std",
        accelerator="auto",
        verbose=False
):
    wandb_logger = WandbLogger(
        name=f'{model_choice}-{sample_method}-{exact_mode}',
        log_model=True, 
        dir='logs',
        save_dir="logs"
    )

    trainer = pl.Trainer(
        max_epochs=model_params["max_epochs"],
        accelerator=accelerator,
        strategy="ddp_find_unused_parameters_true",
        default_root_dir='logs',
        check_val_every_n_epoch=20,
        logger=wandb_logger,
        log_every_n_steps=50,
        enable_progress_bar=verbose,
    )

    start = time()

    training_failed = False
    training_error = None

    try:
        trainer.fit(model=model, datamodule=full_data)
    except Exception as e: 
        training_failed = True
        training_error = str(e) 
        print("Error description")
        print(training_error)
        print("End error description")
    
    wandb_logger.experiment.finish()
    stop = time()

    est_adj_mat = model.scm.f.get_w_adj().detach().cpu().numpy()
    training_time = stop - start 
    metrics = trainer.callback_metrics

    return est_adj_mat, metrics, training_time, training_failed, training_error

def create_table_row(config, trial_id, metrics, model_choice, exact_choice, sampling_method):

    row = {
        "benchmark_name" : config["name"],
        "trial_id" : trial_id,
        "run_id" : str(uuid.uuid4()),
        "method" : f"{model_choice}-{exact_choice}-{sampling_method}"
    }

    for key, val in metrics.items():
        row[key] = val

    return row 

def run_setting(
        data_root_dir, 
        benchmark_root_dir, 
        n_trials=10, 
        verbose=False, 
        model_choice="reclaim_exact", 
        sampling_method="langevin",
        exact_mode="estimate_std",
        accelerator="auto"
):
    
    with open(os.path.join(data_root_dir, "settings.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    model_config = config["model"]
    data_config = config["data"]

    sampling_str = ""
    if model_choice == "reclaim_exact":
        sampling_str = sampling_method + "." + exact_mode + "."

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

    parquet_path = os.path.join(benchmark_root_dir, f"results.{config['name']}.{exp_specific_str}{model_choice}.{sampling_str}parquet")
    results_df = pd.DataFrame()

    for trial in range(n_trials):
        print(f"Trial: {trial+1}/{n_trials}")
        artifacts_dir = os.path.join(data_root_dir, f"trials/trial-{trial}/artifacts")

        # load the GT SCM parameters
        scm = np.load(os.path.join(artifacts_dir, "scm_meas_true.npz"), allow_pickle=True)
        weights = scm["adjacency"]
        sigmas = scm.get("gan_sigmas", scm.get("sigmas"))
        dropout_pi = scm.get("pi", None)

        meas_matrix_A = scm["A"] if data_config.get("meas_process") == "linear-measurements" and "A" in scm else None

        # load the training data files
        data_files = np.load(os.path.join(artifacts_dir, "train_datasets.npz"), allow_pickle=True)
        targets = [[target.item()] for target in data_files["targets"]]
        datasets = [data_files[f"data_{i}"] for i, _ in enumerate(targets)]
        measurements = [data_files[f"measurement_{i}"] for i, _ in enumerate(targets)]

        # load the validation data files
        val_data_files = np.load(os.path.join(artifacts_dir, "val_datasets.npz"), allow_pickle=True)
        val_targets = [target for target in val_data_files["targets"]]
        val_datasets = [val_data_files[f"data_{i}"] for i, _ in enumerate(val_targets)]
        val_measurements = [val_data_files[f"measurement_{i}"] for i, _ in enumerate(val_targets)]

        training_datasets = [
            InterventionDataset(data, target, n_nodes=data_config["n_nodes"]) for data, target in zip(measurements, targets)
        ]

        validation_dataset = [
            InterventionDataset(data, target, n_nodes=data_config["n_nodes"]) for data, target in zip(val_measurements, val_targets)
        ]

        full_dataset = plDataModule(training_datasets, validation_dataset, batch_size=512)

        # initialize the model
        model = initialize_model(
            data_config,
            model_config,
            measurements,
            targets,
            sigmas,
            weights,
            sample_method=sampling_method,
            model_choice=model_choice,
            exact_mode=exact_mode,
            meas_matrix_A=meas_matrix_A,
            dropout_pi=dropout_pi
        )

        # estimated graph, estimated covariance and total training time
        est_graph, final_metrics, training_time, training_failed, training_error = train_model(
                                                                                        model,
                                                                                        full_dataset,
                                                                                        model_config,
                                                                                        model_choice,
                                                                                        sample_method,
                                                                                        exact_mode,
                                                                                        accelerator,
                                                                                        verbose
                                                                                    )

        # save the estimated graph and covariance
        np.savez(os.path.join(artifacts_dir, f"scm_est.{model_choice}-{sample_method}-{exact_mode}.npz"), adjacency=est_graph)

        _, area, _, _ = compute_auprc(
            np.abs(weights) > 0,
            est_graph,
            min_threshold=0,
            logspace=False
        )

        metrics = {
            "nll" : final_metrics["nll"].item(),
            "shd" : final_metrics["shd"].item(),
            "auprc" : area,
            "training_time" : training_time,
            "training_failed" : training_failed,
            "training_error" : training_error if training_failed else ""
        }

        result_row = create_table_row(config, trial, metrics, model_choice, exact_mode, sampling_method)
        results_df = pd.concat([results_df, pd.DataFrame([result_row])], ignore_index=True)
    
    results_df.to_parquet(parquet_path, engine="pyarrow")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", type=str, help='path to the settings file')
    ap.add_argument("--root_out", type=str, help="path to the root folder to store the results")
    ap.add_argument("--n_trials", type=int, default=10, help="number of repeated trials")
    ap.add_argument("--model", type=str, default="reclaim_exact", choices=["reclaim_exact", "reclaim", "nodags"], help="Model to test")
    ap.add_argument("--sample_method", type=str, default="sir", choices=["rejection", "langevin", "sir"], help="Method of sampling missing X in exact posterior inference")
    ap.add_argument("--verbose", action="store_true", default=False, help="Use the flag for printing the loss during training")
    ap.add_argument("--exact_mode", type=str, choices=["learn_std", "estimate_std", "true_std"], default="estimate_std", help="Option to handle learning of measurement process stds")
    ap.add_argument("--accelerator", type=str, default='auto', choices=["auto", "cpu", "gpu"])    
    args = ap.parse_args()
    
    settings_path = args.settings
    data_root_dir = os.path.dirname(settings_path)
    benchmark_root_dir = args.root_out
    verbose = args.verbose
    n_trials = args.n_trials
    model_choice = args.model
    sample_method = args.sample_method
    exact_mode = args.exact_mode
    accelerator = args.accelerator

    run_setting(
        data_root_dir, 
        benchmark_root_dir, 
        n_trials, 
        verbose, 
        model_choice,
        sample_method,
        exact_mode,
        accelerator
    )