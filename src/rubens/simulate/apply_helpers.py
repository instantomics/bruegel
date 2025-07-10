import os
import json
import pathlib
import pickle
import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass

from rubens.simulate.simulate import SimulationOutput

@dataclass
class ApplyResult:
    """The complete result, bundling outputs and the plan used."""

    output: SimulationOutput


def load_and_preprocess_dataset(dataset_row, base_folder):
    """
    Loads and preprocesses data for a single dataset configuration.

    Args:
        dataset_row (pd.Series): A row from the dataset_design DataFrame.
        base_folder (pathlib.Path): The base directory where dataset folders reside.
                                      (Assuming dataset_row["folder"] is relative to this)

    Returns:
        tuple: Contains:
            - X (torch.Tensor): Preprocessed input features.
            - Z (np.ndarray): Ground truth array.
            - Z_weight (np.ndarray): Weights for ground truth (handling NaNs).
            - P (np.ndarray): Placeholder P array.
            - A (np.ndarray): Placeholder A array.
            - dataset_folder (pathlib.Path): Path to the specific dataset folder.
            - obs (dict): Loaded observation metadata.
            - var (dict): Loaded variable metadata.
            - dataset_id (any): The ID (index) of the dataset row.
        Returns None if any required file is missing.
    """
    try:
        dataset_id = dataset_row.name # Assuming index is the ID
        # Construct full path if dataset_row["folder"] is relative
        # If dataset_row["folder"] is already absolute, adjust accordingly
        dataset_folder = base_folder / dataset_row["folder"]
        dataset_folder.mkdir(parents=True, exist_ok=True)

        features_path = dataset_folder / "features" / dataset_row["features"]
        input_path = dataset_folder / "inputs" / dataset_row["input"]
        groundtruth_path = dataset_folder / "groundtruths" / dataset_row["groundtruth"]

        # Load metadata
        with (features_path / "var.pickle").open("rb") as f:
            var = pickle.load(f)
        with (features_path / "obs.pickle").open("rb") as f:
            obs = pickle.load(f)

        # Load input features
        with (input_path / "X.pickle").open("rb") as f:
            X_loaded = pickle.load(f)

        # Load ground truth
        with (groundtruth_path / "Zs.pickle").open("rb") as f:
            Zs = pickle.load(f)

        # --- Preprocessing ---
        # Ground Truth Z
        Z = np.stack([Zi[obs["ix"]] for Zi in Zs])
        Z_weight = np.ones_like(Z)
        Z_weight[np.isnan(Z)] = 0
        Z[np.isnan(Z)] = 0

        # Placeholders P and A
        P = np.ones((Z.shape[0]))
        A = np.ones((len(Zs), len(var)))

        # Input features X
        if "SparseCSRView" in str(type(X_loaded)):
            X_loaded = X_loaded.toarray()
        elif "csr_matrix" in str(type(X_loaded)):
            X_loaded = X_loaded.toarray()
        X = X_loaded[obs["ix"], :][:, var["ix"]].copy()[..., None]

        # X = X - np.quantile(X, axis=0, q=0.01)
        # X = X / (np.quantile(X, 0.99, axis=0, keepdims=True)[0] + 1e-4) # Add epsilon for stability
        # X = np.clip(X, 0, 1)  # Ensure values are between 0 and 1

        print(f"Successfully loaded and preprocessed dataset: {dataset_id}")
        return X, Z, Z_weight, P, A, dataset_folder, obs, var, dataset_id

    except FileNotFoundError as e:
        print(f"Error loading data for dataset {dataset_row.name}: {e}. Skipping.")
        return None
    # except Exception as e:
    #     print(f"An unexpected error occurred during data loading/preprocessing for dataset {dataset_row.name}: {e}")
    #     return None

# %%
def process_prediction(pred_global, preds_rows, preds_cols):
    """
    Processes raw model outputs into scaled z, p, and a arrays.

    Args:
        pred_global (torch.Tensor): Global predictions from the model.
        preds_rows (torch.Tensor): Row predictions from the model.
        preds_cols (torch.Tensor): Column predictions from the model.

    Returns:
        tuple: Contains:
            - z (np.ndarray): Processed and scaled row predictions.
            - p (np.ndarray): Processed global predictions.
            - a (np.ndarray): Processed and sigmoided column predictions.
    """
    # Process row predictions (z)
    z_raw = preds_rows[0, :, :, 0].cpu().numpy()[None] # Remove batch, select output dim
    # Scale z per object
    z_min = z_raw.min(axis=-1, keepdims=True)
    z_max = z_raw.max(axis=-1, keepdims=True)
    z = (z_raw - z_min) / (z_max - z_min + 1e-6) # Add epsilon for stability

    # Process global predictions (p)
    p = pred_global.cpu().numpy()

    # Process column predictions (a)
    # Apply sigmoid as done in the original script
    a = torch.sigmoid(preds_cols[0, :, :, 0]).cpu().numpy()[None] # Remove batch, select output dim

    return z, p, a

# %%

# --- Function 2: Load Model and Configuration ---

def load_model_and_config(run_folder, device):
    """
    Loads model configuration and the pre-trained model state dict.

    Args:
        run_folder (pathlib.Path): Folder containing the model and config files.
        device (str): The device to load the model onto ('cuda:0', 'cpu', etc.).

    Returns:
        tuple: Contains:
            - model (torch.nn.Module): The loaded model, set to eval mode.
            - surroparams (dict): The surrogate model parameters.
            - simparams (dict): The simulation parameters.
        Returns None if model or config files are missing.
    """
    model_path = run_folder / "best_matrix_transformer_model.pth"
    simparams_path = run_folder / "simparams.json"
    surroparams_path = run_folder / "surroparams.json"

    if not model_path.exists():
        # print(f"Model file not found: {model_path}. Skipping run.")
        return None
    if not simparams_path.exists() or not surroparams_path.exists():
        print(f"Config file(s) not found in {run_folder}. Skipping run.")
        return None

    try:
        with simparams_path.open("r") as f:
            simparams = json.load(f)
        with surroparams_path.open("r") as f:
            surroparams_loaded = json.load(f)

        # Default surrogate parameters
        default_surroparams = {
            "embed_dim": 128, "num_heads": 8, "num_encoder_layers": 4,
            "num_decoder_layers": 2, "num_objects": 2, "dim_feedforward_encoder": 64,
            "dim_feedforward_decoder": 64, "num_heads_encoder": None,
            "num_heads_decoder": None, "dropout": 0.0, "batch_size": 256,
            "folder": "./", # This might not be needed if run_folder is passed
        }
        surroparams = {**default_surroparams, **surroparams_loaded}

        # Initialize model (Ensure AxialObjectMatrixTransformer is accessible)
        model = AxialObjectMatrixTransformer(
            embed_dim=surroparams["embed_dim"],
            num_heads=surroparams["num_heads"],
            num_encoder_layers=surroparams["num_encoder_layers"],
            num_decoder_layers=surroparams["num_decoder_layers"],
            num_objects=surroparams["num_objects"],
            output_dim_global=1, output_dim_row=1, output_dim_col=1,
            dim_feedforward_encoder=surroparams["dim_feedforward_encoder"],
            dim_feedforward_decoder=surroparams["dim_feedforward_decoder"],
            dropout=surroparams["dropout"],
            num_heads_encoder=surroparams["num_heads_encoder"],
            num_heads_decoder=surroparams["num_heads_decoder"],
        )

        # Load state dict
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device).eval() # Set to evaluation mode

        return model, surroparams, simparams

    except Exception as e:
        print(f"Error loading model or config from {run_folder}: {e}")
        return None

