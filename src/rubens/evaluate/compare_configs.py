import dataclasses
from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Tuple, TypeVar, Union

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


def _make_hashable(value: Any) -> Any:
    """Converts a value to a hashable type for use in dictionary keys or sets."""
    if isinstance(value, list):
        return tuple([_make_hashable(v) for v in value])
    if isinstance(value, slice):
        return (value.start, value.stop, value.step)
    if NUMPY_AVAILABLE and isinstance(value, np.ndarray):
        # Convert array to a hashable representation (its bytes)
        return value.tobytes()
    # Most other types (int, float, str, bool, None, tuple) are already hashable
    return value


def _flatten_dataclass(dc_instance: Any, ignore_keys: Set[str], prefix: str = "") -> Dict[str, Any]:
    """
    Recursively flattens a dataclass instance into a dictionary.

    Args:
        dc_instance: The dataclass instance to flatten.
        ignore_keys: A set of full path keys to ignore.
        prefix: The current path prefix for keys.

    Returns:
        A dictionary mapping full path keys to their values.
    """
    flat_dict = {}
    if not dataclasses.is_dataclass(dc_instance):
        return {}

    for field in dataclasses.fields(dc_instance):
        full_path = f"{prefix}.{field.name}" if prefix else field.name
        if full_path in ignore_keys:
            continue

        value = getattr(dc_instance, field.name)

        if dataclasses.is_dataclass(value):
            flat_dict.update(_flatten_dataclass(value, ignore_keys, prefix=full_path))
        else:
            flat_dict[full_path] = value

    return flat_dict


def group_by_single_param_diff(
    instances: Union[List[Any], Dict[str, Any]],
    ignore_keys: Optional[List[str]] = None,
    param_of_interest: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Groups dataclass instances that differ by a single parameter.

    If `param_of_interest` is specified, it will only find groups where
    that specific parameter is the one that varies.

    Args:
        instances: A list or dictionary of dataclass instances to group.
        ignore_keys: A list of dot-separated keys to ignore during comparison.
        param_of_interest: An optional specific parameter key. If provided,
                           only groups varying by this parameter are returned.

    Returns:
        A list of dictionaries, where each dictionary represents a group.
    """
    if not instances:
        return []

    is_dict_input = isinstance(instances, dict)
    items_to_process = list(instances.items()) if is_dict_input else list(enumerate(instances))
    groups = defaultdict(list)
    ignore_keys_set = set(ignore_keys or [])

    for identifier, original_instance in items_to_process:
        flat_dict = _flatten_dataclass(original_instance, ignore_keys_set)

        # Determine which parameters to check for variation
        if param_of_interest:
            # If a specific parameter is requested, only check that one
            params_to_check = [param_of_interest]
        else:
            # Otherwise, check all parameters
            params_to_check = list(flat_dict.keys())

        # This check is now inside the loop to handle the case where a specific
        # param_of_interest might not exist in every single instance.
        hashable_items = {k: _make_hashable(v) for k, v in flat_dict.items()}

        for param_name in params_to_check:
            if param_name not in flat_dict:
                continue  # Skip if this instance doesn't have the parameter

            # Create a signature by removing the current parameter
            signature_items = {k: v for k, v in hashable_items.items() if k != param_name}
            signature = frozenset(signature_items.items())

            # The group key is a tuple of the varying param's name and its signature
            group_key = (param_name, signature)

            groups[group_key].append(
                {
                    "identifier": identifier,
                    "instance": original_instance,
                    "value": flat_dict[param_name],
                }
            )

    # Filter and format the results (this part remains the same)
    result_groups = []
    for (param_name, _), items in groups.items():
        if len(items) < 2:
            continue
        unique_values = {_make_hashable(item["value"]) for item in items}
        if len(unique_values) < 2:
            continue

        if is_dict_input:
            grouped_instances = {item["identifier"]: item["instance"] for item in items}
        else:
            grouped_instances = [item["instance"] for item in items]

        result_groups.append(
            {
                "varying_parameter": param_name,
                "instances": grouped_instances,
                "values": [item["value"] for item in items],
            }
        )

    return result_groups


def group_by_n_param_diffs(
    instances: Union[List[Any], Dict[str, Any]],
    n_diffs: int,
    params_of_interest: Optional[List[str]] = None,
    ignore_keys: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Groups dataclass instances that differ by a specified number of parameters,
    optionally restricted to a specific set of parameters.

    Args:
        instances: A list or dictionary of dataclass instances to group.
        n_diffs: The exact number of parameters that must be different.
        params_of_interest: An optional list of parameter keys. If provided,
                            only combinations of these parameters will be
                            considered for variation.
        ignore_keys: A list of dot-separated keys to ignore during comparison.

    Returns:
        A list of dictionaries, where each dictionary represents a group.
    """
    if not instances or n_diffs < 1:
        return []

    is_dict_input = isinstance(instances, dict)
    items_to_process = list(instances.items()) if is_dict_input else list(enumerate(instances))
    groups = defaultdict(list)
    ignore_keys_set = set(ignore_keys or [])

    for identifier, original_instance in items_to_process:
        flat_dict = _flatten_dataclass(original_instance, ignore_keys_set)
        hashable_items = {k: _make_hashable(v) for k, v in flat_dict.items()}

        # Determine the pool of parameters from which to form combinations
        if params_of_interest:
            # Use only the specified subset of parameters that exist in the instance
            candidate_params = sorted([p for p in params_of_interest if p in flat_dict])
        else:
            # No specific params given, use all available params from the instance
            candidate_params = sorted(list(flat_dict.keys()))

        # A group can't be formed if we have fewer candidate params than n_diffs
        if len(candidate_params) < n_diffs:
            continue

        # Iterate over all combinations of n_diffs from our candidate pool
        for varying_params_tuple in combinations(candidate_params, n_diffs):
            varying_params_set = set(varying_params_tuple)
            
            # The signature is everything EXCEPT the varying parameters
            signature_items = {
                k: v for k, v in hashable_items.items() if k not in varying_params_set
            }
            signature = frozenset(signature_items.items())
            
            group_key = (varying_params_tuple, signature)
            varying_values = {
                param_name: flat_dict[param_name] for param_name in varying_params_tuple
            }

            groups[group_key].append({
                "identifier": identifier,
                "instance": original_instance,
                "values": varying_values
            })

    # Filter and format the results (this part is unchanged)
    result_groups = []
    for (varying_params, _), items in groups.items():
        if len(items) < 2:
            continue
        unique_values_set = set(tuple(sorted(item['values'].items())) for item in items)
        if len(unique_values_set) < 2:
            continue

        if is_dict_input:
            grouped_instances = {item['identifier']: item['instance'] for item in items}
        else:
            grouped_instances = [item['instance'] for item in items]

        result_groups.append({
            "varying_parameters": list(varying_params),
            "instances": grouped_instances,
            "values": [item['values'] for item in items],
        })

    return result_groups



_sentinel = object()


def compare_dataclasses(
    dc1: Any, dc2: Any, ignore_keys: Optional[List[str]] = None
) -> Dict[str, Tuple[Any, Any]]:
    """
    Compares two dataclass instances and returns a dictionary of their differences.

    The function handles nested dataclasses, complex types like numpy arrays,
    and allows specific keys to be ignored.

    Args:
        dc1: The first dataclass instance.
        dc2: The second dataclass instance.
        ignore_keys: An optional list of dot-separated keys to ignore
                     during the comparison.

    Returns:
        A dictionary where each key is the dot-path of a differing parameter
        and the value is a tuple `(value_from_dc1, value_from_dc2)`.
        If a key is present in one instance but not the other, its value
        will be represented by the string "<MISSING>".
    """
    ignore_keys_set = set(ignore_keys or [])

    # Flatten both instances
    flat1 = _flatten_dataclass(dc1, ignore_keys=ignore_keys_set)
    flat2 = _flatten_dataclass(dc2, ignore_keys=ignore_keys_set)

    # Get all unique keys from both instances
    all_keys = set(flat1.keys()) | set(flat2.keys())

    differences = {}
    for key in sorted(list(all_keys)):
        val1 = flat1.get(key, _sentinel)
        val2 = flat2.get(key, _sentinel)

        are_equal = False
        if NUMPY_AVAILABLE and (isinstance(val1, np.ndarray) or isinstance(val2, np.ndarray)):
            # Special handling for numpy arrays
            if isinstance(val1, np.ndarray) and isinstance(val2, np.ndarray):
                are_equal = np.array_equal(val1, val2)
            else:
                are_equal = False  # One is an array, the other isn't
        else:
            # Standard comparison for other types
            are_equal = val1 == val2

        if not are_equal:
            # If values differ, record them. Use a placeholder for missing keys.
            v1_to_report = val1 if val1 is not _sentinel else "<MISSING>"
            v2_to_report = val2 if val2 is not _sentinel else "<MISSING>"
            differences[key] = (v1_to_report, v2_to_report)

    return differences


def dataclasses_to_dataframe(
    instances: Union[List[Any], Dict[str, Any]],
    include_keys: Optional[List[str]] = None,
    ignore_keys: Optional[List[str]] = None,
) -> "pd.DataFrame":
    """
    Converts a list or dictionary of dataclass instances into a pandas DataFrame.

    Each instance becomes a row. If the input is a dictionary, its keys are
    used for the DataFrame index. Otherwise, a default RangeIndex is used.
    Each parameter becomes a column with a dot-separated name.

    Args:
        instances: A list or dictionary of dataclass instances.
        include_keys: Optional list of specific keys to include as columns.
        ignore_keys: Optional list of keys to exclude from the DataFrame.

    Returns:
        A pandas DataFrame representing the collection of instances.
    """
    if not PANDAS_AVAILABLE:
        raise ImportError(
            "pandas is required for this function. Please install it with 'pip install pandas'."
        )
    if not instances:
        return pd.DataFrame()

    ignore_keys_set = set(ignore_keys or [])
    is_dict_input = isinstance(instances, dict)

    if is_dict_input:
        # For dict input, keys become the index
        flattened_data = {
            key: _flatten_dataclass(inst, ignore_keys_set) for key, inst in instances.items()
        }
        df = pd.DataFrame.from_dict(flattened_data, orient="index")
    else:
        # For list input, we get a default RangeIndex
        all_flat_data = [_flatten_dataclass(inst, ignore_keys_set) for inst in instances]
        df = pd.DataFrame(all_flat_data)

    if include_keys is not None:
        existing_keys_to_include = [key for key in include_keys if key in df.columns]
        df = df[existing_keys_to_include]

    return df
