import os, argparse, yaml 

# data parameters
data_params = {
    "n_nodes": 10,
    "n_measurements": 15,
    "expected_density": 2, 
    "enforce_dag": False, 
    "samples_per_inter": 1000,
    # "min_sigma": 0.5, 
    # "max_sigma": 1.0,
    "n_inters" : -1,
    "beta": 1.0,
    "min_val_target_size": 2,
    "max_val_target_size": 2,
    "val_samples_per_inter": 250,
    "val_n_inters": 5,
    "confounders": False,
    "seed": 2026,
    "fixed_intervention": False,
    "meas_process": "linear-measurements",
    "dropout": False,
    "binary_matrix": False,
}

model_params = {
    "lip_constant": 0.9,
    "activation": "tanh",
    "n_power_series": 5, 
    "var_decoder_n_layers": 2,
    "var_decoder_hidden_dim": 16,
    "var_encoder_n_layers": 2, 
    "var_encoder_hidden_dim": 64,
    "lr": 1e-2, 
    "lambda_c": 1e-3, 
    "rho": 1e-2, 
    "glasso_iters": 2, 
    "mat_thresh": 0.6,
    "max_epochs": 300,
    "min_accept_factor": 0.5,
    "langevin_step_size": 1e-6,
    "n_steps": 20,
    "sir_num_particles": 100,
    "extra_meas_ratio": 2.0,
}

eval_params = {
    "metrics" : ["shd", "auprc", "nll"]
}


variable_params = {
    "min_sigma": [0.1, 0.3, 0.5, 0.7, 0.9],
    "max_sigma": [0.4, 0.6, 0.8, 1.0, 1.2]
}

exp_name = "varying-sigma-linear"

def main(benchmark_root: str):

    cfg = {
        "name": exp_name,
        "data": {},
        "model": {}, 
        "eval": {}
    }

    for param, val in data_params.items():
        cfg["data"][param] = val 
    
    for param, val in model_params.items():
        cfg["model"][param] = val 
    
    for param, val in eval_params.items():
        cfg["eval"][param] = val 
    
    exp_dir = os.path.join(benchmark_root, exp_name)

    for min_sigma, max_sigma in zip(variable_params["min_sigma"], variable_params["max_sigma"]):
        settings_dir = os.path.join(exp_dir, f"min_sigma_{min_sigma}")
        cfg["data"]["min_sigma"] = min_sigma
        cfg["data"]["max_sigma"] = max_sigma 
    
        if not os.path.exists(settings_dir):
            os.makedirs(settings_dir)
        
        with open(os.path.join(settings_dir, "settings.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="./", help="root directory to write the config files")

    args = ap.parse_args()

    benchmark_root = args.outdir

    main(benchmark_root)