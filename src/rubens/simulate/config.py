import yaml
import argparse
import numpy as np
import torch
import pickle


def load_and_merge_config(config_path, cli_args):
    """Loads a YAML config file and merges any command-line overrides."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Override with command-line arguments if they were provided
    # This checks if the user actually typed the flag, e.g., --num_simulations 10
    cli_vars = vars(cli_args)
    for key, value in cli_vars.items():
        if value is not None and key != "config":
            # This simple override assumes a flat structure in argparse
            # that maps to the top-level keys in the YAML file.
            # For nested keys, you might need a more complex update function.
            # Example: Overriding a nested parameter
            if key in config:
                config[key] = value
            if key in config["execution"]:
                config["execution"][key] = value
            elif key in config["simulation"]:
                config["simulation"][key] = value
            elif key in config["model"]:
                config["model"][key] = value

    # Handle auto device selection
    if config["execution"]["device"] == "auto":
        config["execution"]["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"

    process_simulation_config(config["simulation"])

    return config


def load_and_merge_simulation_config(config_path, cli_args):
    """Loads a YAML config file and merges any command-line overrides."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    cli_vars = vars(cli_args)
    for key, value in cli_vars.items():
        if value is not None and key != "config":
            if key in config:
                config[key] = value

    process_simulation_config(config)

    return config

def process_simulation_config(config):
    config["effect_type_probabilities"] = np.array(
        config["effect_type_probabilities"]
    )

    # Create the z_types_p and x_types_p from the single values
    p_emp_z = config["p_empirical_z"]
    p_emp_x = config["p_empirical_x"]
    config["z_types_p"] = np.array([1, p_emp_z])
    config["z_types_p"] = config["z_types_p"] / np.sum(
        config["z_types_p"]
    )
    config["x_types_p"] = np.array([1, p_emp_x])
    config["x_types_p"] = config["x_types_p"] / np.sum(
        config["x_types_p"]
    )


def load_and_merge_surrogate_config(config_path, cli_args):
    """Loads a YAML config file and merges any command-line overrides."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    cli_vars = vars(cli_args)
    for key, value in cli_vars.items():
        if value is not None and key != "config":
            if key in config:
                config[key] = value

    process_surrogate_config(config)

    return config

def process_surrogate_config(config):
    pass



def load_and_merge_evaluate_config(config_path, cli_args):
    """Loads a YAML config file and merges any command-line overrides."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    cli_vars = vars(cli_args)
    for key, value in cli_vars.items():
        if value is not None and key != "config":
            if key in config:
                config[key] = value

    process_evaluate_config(config)

    return config

def process_evaluate_config(config):
    pass


def define_arguments():
    """Defines command-line arguments for overriding the config file."""
    parser = argparse.ArgumentParser(
        description="Run simulation and model training from a config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yml",
        help="Path to the YAML configuration file.",
    )

    # Add arguments for parameters you might want to override frequently.
    # Set `default=None` so we can detect if they were user-provided.
    parser.add_argument(
        "--num_simulations",
        type=int,
        default=None,
        help="Override number of simulations.",
    )
    parser.add_argument(
        "--simulation_seed", type=int, default=None, help="Override simulation seed."
    )
    parser.add_argument(
        "--simulation_folder", type=str, default=None, help="Override the simulation folder."
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override the device (e.g., 'cpu', 'cuda:0').",
    )
    parser.add_argument("--f")

    return parser.parse_args()


def define_simulation_arguments():
    """Defines command-line arguments for overriding the config file."""
    parser = argparse.ArgumentParser(
        description="Run simulation and model training from a config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="simulation_config.yml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument("--f")

    return parser.parse_args()

def define_surrogate_arguments():
    """Defines command-line arguments for overriding the config file."""
    parser = argparse.ArgumentParser(
        description="Run surrogate and model training from a config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="surrogate_config.yml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument("--f")

    return parser.parse_args()

def define_evaluate_arguments():
    """Defines command-line arguments for overriding the config file."""
    parser = argparse.ArgumentParser(
        description="Run evaluate and model training from a config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="evaluation_config.yml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument("--f")

    return parser.parse_args()

def load_empirical_data(config):
    """Loads and preprocesses empirical data based on path in config."""
    path = config.get("empirical_data_path")
    if not path:
        print("No empirical data path provided in config.")
        return {}

    print(f"Loading empirical data from: {path}")
    try:
        # This part remains the same as your original script
        with open(f"{path}/groundtruths/a/Zs.pickle", "rb") as f:
            z_ec_raw = np.stack(pickle.load(f)).T
        with open(f"{path}/inputs/magic/X.pickle", "rb") as f:
            X_ec_raw = pickle.load(f)
        with open(f"{path}/features/a/var.pickle", "rb") as f:
            var_ec = pickle.load(f).query(
                "symbol in ['Fos', 'Jun', 'Vwf', 'Lyve1', 'Dll4', 'Wnt2', 'Wnt9b']"
            )
        with open(f"{path}/features/a/obs.pickle", "rb") as f:
            obs_ec = pickle.load(f)

        z_ec = z_ec_raw[obs_ec["ix"]]
        X_ec = X_ec_raw[obs_ec["ix"], :][:, var_ec["ix"]]
        X_ec = (X_ec - X_ec.min(axis=0, keepdims=True)) / (
            X_ec.max(axis=0, keepdims=True) - X_ec.min(axis=0, keepdims=True) + 1e-6
        )
        print(f"Loaded empirical data: Z shape {z_ec.shape}, X shape {X_ec.shape}")
        return {"z_ec": z_ec, "X_ec": X_ec}
    except FileNotFoundError as e:
        print(f"Warning: Could not load empirical data. File not found: {e.filename}")
        return {}
