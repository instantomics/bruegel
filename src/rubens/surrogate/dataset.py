import logging
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate

logger = logging.getLogger(__name__)


# def collate_fn_for_dataclass(batch: List[MatrixSample]):
#     # (The function defined above)
#     if not is_dataclass(batch[0]):
#         return default_collate(batch)

#     collated_data = {}
#     for field in fields(batch[0]):
#         values = [getattr(s, field.name) for s in batch]
#         # If all values for this field are None, then the batched value is None
#         if all(v is None for v in values):
#             collated_data[field.name] = None
#         else:
#             # Otherwise, use the default collate to stack them.
#             # This assumes that for a given batch, a field is either never None or always a Tensor.
#             collated_data[field.name] = default_collate([v for v in values if v is not None])

#     return type(batch[0])(**collated_data)


def to(self, device, non_blocking=True):
    """
    Moves all tensor fields in the dataclass to the specified device.
    Returns a new instance of the dataclass with the moved tensors.
    """
    new_data = {}
    # Iterate over all the fields of the dataclass
    for field in fields(self):
        # Get the value of the field for the current instance
        value = getattr(self, field.name)

        # If the value is a tensor, move it to the device
        if isinstance(value, torch.Tensor):
            new_data[field.name] = value.to(device, non_blocking=non_blocking)
        # Otherwise, keep the value as is (e.g., for 'idx')
        else:
            new_data[field.name] = value

    # Create a new instance of the same class with the updated data
    return type(self)(**new_data)

@dataclass
class MatrixSample:
    # --- Define your fields with type hints ---
    X: torch.Tensor
    Z: torch.Tensor
    A: torch.Tensor
    P: torch.Tensor
    idx: int
    Xrows: Optional[torch.Tensor] = None
    Xcols: Optional[torch.Tensor] = None

    to = to

@dataclass
class MatrixSampleFull:
    # --- Define your fields with type hints ---
    X: torch.Tensor
    Z: torch.Tensor
    A: torch.Tensor
    P: torch.Tensor
    idx: int
    Zc: Optional[torch.Tensor] = None
    Ac: Optional[torch.Tensor] = None

    to = to




class MatrixDataset(Dataset):
    def __init__(self, folder):
        # load as memory-mapped numpy arrays
        self.folder = folder

        self.Xr_zarr = zarr.open(folder / "Xr.zarr")
        X_feature_order = self.Xr_zarr["expression_feature"][:].tolist()
        X_features_oi = ["count"]
        self.X_features_ixs = [
            X_feature_order.index(feature)
            for feature in X_features_oi
            if feature in X_feature_order
        ]
        self.X = self.Xr_zarr["Xr"]
        logger.info(
            f"Using features {X_features_oi} with indices {self.X_features_ixs} from {X_feature_order}"
        )

        self.Ar_zarr = zarr.open(folder / "Ar.zarr")
        A_feature_order = self.Ar_zarr["gene_feature"][:].tolist()
        A_features_oi = ["llr_removal"]
        self.A_features_ixs = [
            A_feature_order.index(feature)
            for feature in A_features_oi
            if feature in A_feature_order
        ]
        self.A = self.Ar_zarr["Ar"]
        logger.info(
            f"Using features {A_features_oi} with indices {self.A_features_ixs} from {A_feature_order}"
        )

        self.Zr_zarr = zarr.open(folder / "Zr.zarr")
        Z_feature_order = self.Zr_zarr["cell_feature"][:].tolist()
        Z_features_oi = ["position"]
        self.Z_features_ixs = [
            Z_feature_order.index(feature)
            for feature in Z_features_oi
            if feature in Z_feature_order
        ]
        self.Z = self.Zr_zarr["Zr"]
        logger.info(
            f"Using features {Z_features_oi} with indices {self.Z_features_ixs} from {Z_feature_order}"
        )

        self.P_zarr = zarr.open(folder / "P.zarr")
        P_feature_order = self.P_zarr["process_feature"][:].tolist()
        P_features_oi = ["llr_removal"]
        self.P_features_ixs = [
            P_feature_order.index(feature)
            for feature in P_features_oi
            if feature in P_feature_order
        ]
        self.P = self.P_zarr["P"]
        logger.info(
            f"Using features {P_features_oi} with indices {self.P_features_ixs} from {P_feature_order}"
        )
        self.num_samples = len(self.X)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx) -> MatrixSample:
        X = self.X[idx].astype(np.float32)
        X = X[..., self.X_features_ixs]

        Z = self.Z[idx].astype(np.float32)
        Z = Z[..., self.Z_features_ixs]

        A = self.A[idx].astype(np.float32)
        A = A[..., self.A_features_ixs]

        P = self.P[idx].astype(np.float32)
        P = P[..., self.P_features_ixs]

        # Convert to tensors
        X_tensor = torch.from_numpy(X)
        Z_tensor = torch.from_numpy(Z)
        A_tensor = torch.from_numpy(A)
        P_tensor = torch.from_numpy(P)

        # At the end, return an instance of the dataclass
        return MatrixSample(
            X=X_tensor,
            Z=Z_tensor,
            A=A_tensor,
            P=P_tensor,
            idx=idx,
            # Xrows=Xrows_tensor,
            # Xcols=Xcols_tensor,
            # Llr_p=Llr_p_tensor,
            # Llr_pg=Llr_pg_tensor
        )

    @property
    def num_Xrows(self):
        return 0

    @property
    def num_Xcols(self):
        return 0

    @property
    def num_X(self):
        return len(self.X_features_ixs)



#
# --- 2. The New "Lazy" Dataset ---
# This dataset is extremely simple and fast. Its only job is to return indices.
#

class IndexMatrixDataset(Dataset):
    """
    A Dataset that only holds the total number of samples and returns an
    index when queried. The actual data loading is deferred to the collator.
    """
    def __init__(self, start, stop):
        self.start = start
        self.stop = stop
        self.num_samples = stop - start

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int) -> int:
        """
        Returns the index as an integer. This is used by the DataLoader to
        create batches of indices.
        """
        if isinstance(idx, slice):
            return list(range(self.start + idx.start, self.start + idx.stop, idx.step or 1))
        elif isinstance(idx, list):
            idx = np.array(idx)
        return self.start + idx

#
# --- 3. The New "Smart" Batch Collator ---
# This class does all the heavy lifting. It gets a list of indices
# and performs a single efficient batched read from Zarr.
#

class MatrixBatchCollator:
    def __init__(self, folder: Path = None, simulations=None, start=0, P_scale=1.0, A_scale=1.0, Z_scale=1.0, P_class_cutoff = 0.):
        self.start = start
        self.P_scale = P_scale
        self.A_scale = A_scale
        self.Z_scale = Z_scale
        self.P_class_cutoff = P_class_cutoff

        use_sim = simulations is not None

        specs = {
            "X": ("Xr", "expression_feature", ["count"]),
            "A": ("Ar", "gene_feature", ["llr_removal"]),
            "Z": ("Zr", "cell_feature", ["position"]),
            "P": ("P", "process_feature", ["llr_removal"]),
            "Zrc": ("Zrc", "cell_feature", ["cluster_perc"]),
            "Arc": ("Arc", "gene_feature", ["cluster_perc"]),
        }

        for attr, (key, dim, features) in specs.items():
            if use_sim:
                data = getattr(simulations, key)
                feature_order = data.coords[dim].values.tolist()
            else:
                z = zarr.open(str(folder / f"{key}.zarr"), mode='r')
                feature_order = z[dim][:].tolist()
                data = z[key]

            setattr(self, attr, data)
            setattr(self, f"{attr}_features_ixs", [feature_order.index(f) for f in features])
            logger.info(f"Collator using {key} features: {features}")


    def __call__(self, batch_indices: list[int]) -> MatrixSample:
        """
        Collates a batch of data from either xarray (simulations) or Zarr (disk) input.
        """
        # Handle different types of batch indices
        if isinstance(batch_indices, slice):
            idx = np.arange(batch_indices.start or 0, batch_indices.stop, batch_indices.step or 1)
        elif isinstance(batch_indices, list):
            idx = np.array(batch_indices, dtype=int)
        else:
            idx = np.sort(np.array(batch_indices, dtype=int))

        def _select(data, feature_ixs):
            if hasattr(data, "isel"):  # xarray
                return data.values[idx][..., feature_ixs].astype(np.float32)
            else:  # Zarr or numpy-like
                return data.get_orthogonal_selection(idx)[..., feature_ixs].astype(np.float32)

        X_tensor = torch.from_numpy(_select(self.X, self.X_features_ixs))
        Z_tensor = torch.from_numpy(_select(self.Z, self.Z_features_ixs) * self.Z_scale)
        A_tensor = torch.from_numpy(_select(self.A, self.A_features_ixs) * self.A_scale)
        P_tensor = torch.from_numpy(_select(self.P, self.P_features_ixs))
        P_tensor = torch.concat([
            P_tensor[..., 0:1] * self.P_scale, 
            (P_tensor[..., 0:1] > self.P_class_cutoff).float()
        ], dim=-1)
        Xrows_tensor = torch.from_numpy(_select(self.Zrc, self.Zrc_features_ixs))
        Xcols_tensor = torch.from_numpy(_select(self.Arc, self.Arc_features_ixs))

        # Finalize index tensor
        idx_tensor = torch.tensor(idx + self.start, dtype=torch.long)

        return MatrixSample(
            X=X_tensor,
            Z=Z_tensor,
            A=A_tensor,
            P=P_tensor,
            Xrows=Xrows_tensor,
            Xcols=Xcols_tensor,
            idx=idx_tensor
        )
    
    @property
    def num_Xrows(self):
        return len(self.Zrc_features_ixs)

    @property
    def num_Xcols(self):
        return len(self.Arc_features_ixs)

    @property
    def num_X(self):
        return len(self.X_features_ixs)
    


class MatrixBatchCollatorFull:
    def __init__(self, folder: Path = None, simulations=None, start=0, P_scale=1.0, A_scale=1.0, Z_scale=1.0, P_class_cutoff = 0.):
        self.start = start
        self.P_scale = P_scale
        self.A_scale = A_scale
        self.Z_scale = Z_scale
        self.P_class_cutoff = P_class_cutoff

        use_sim = simulations is not None
        specs = {
            "X": ("X", "expression_feature", ["count"]),
            "A": ("A", "gene_feature", ["llr_removal"]),
            "Z": ("Z", "cell_feature", ["position"]),
            "P": ("P", "process_feature", ["llr_removal"]),
            "Zc": ("Zc", "cell_feature", ["cluster"]),
            "Ac": ("Ac", "gene_feature", ["cluster"]),
        }

        for attr, (key, dim, features) in specs.items():
            if use_sim:
                data = getattr(simulations, key)
                feature_order = data.coords[dim].values.tolist()
            else:
                z = zarr.open(str(folder / f"{key}.zarr"), mode='r')
                feature_order = z[dim][:].tolist()
                data = z[key]

            setattr(self, attr, data)
            setattr(self, f"{attr}_features_ixs", [feature_order.index(f) for f in features])
            logger.info(f"Collator using {key} features: {features}")


    def __call__(self, batch_indices: list[int]) -> MatrixSample:
        """
        Collates a batch of data from either xarray (simulations) or Zarr (disk) input.
        """
        # Handle different types of batch indices
        if isinstance(batch_indices, slice):
            idx = np.arange(batch_indices.start or 0, batch_indices.stop, batch_indices.step or 1)
        elif isinstance(batch_indices, list):
            idx = np.array(batch_indices, dtype=int)
        else:
            idx = np.sort(np.array(batch_indices, dtype=int))

        def _select(data, feature_ixs):
            if hasattr(data, "isel"):  # xarray
                return data.values[idx][..., feature_ixs].astype(np.float32)
            else:  # Zarr or numpy-like
                return data.get_orthogonal_selection(idx)[..., feature_ixs].astype(np.float32)

        X_tensor = torch.from_numpy(_select(self.X, self.X_features_ixs))
        Z_tensor = torch.from_numpy(_select(self.Z, self.Z_features_ixs) * self.Z_scale)
        A_tensor = torch.from_numpy(_select(self.A, self.A_features_ixs) * self.A_scale)
        P_tensor = torch.from_numpy(_select(self.P, self.P_features_ixs))
        P_tensor = torch.concat([
            P_tensor[..., 0:1] * self.P_scale, 
            (P_tensor[..., 0:1] > self.P_class_cutoff).float()
        ], dim=-1)
        Zc_tensor = torch.from_numpy(_select(self.Zc, self.Zc_features_ixs))
        Ac_tensor = torch.from_numpy(_select(self.Ac, self.Ac_features_ixs))

        # Finalize index tensor
        idx_tensor = torch.tensor(idx + self.start, dtype=torch.long)

        return MatrixSampleFull(
            X=X_tensor,
            Z=Z_tensor,
            A=A_tensor,
            P=P_tensor,
            Zc=Zc_tensor,
            Ac=Ac_tensor,
            idx=idx_tensor
        )
    
    @property
    def num_Xrows(self):
        return len(self.Zrc_features_ixs)

    @property
    def num_Xcols(self):
        return len(self.Arc_features_ixs)

    @property
    def num_X(self):
        return len(self.X_features_ixs)