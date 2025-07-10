# file: dataclass_json_utils.py

import json
import numpy as np
import dataclasses
from typing import Any, Type, TypeVar, get_origin, get_args, Union

T = TypeVar('T')

# ===================================================================
# 1. CUSTOM JSON ENCODER FOR NUMPY
# ===================================================================

class NumpyJSONEncoder(json.JSONEncoder):
    """
    A custom JSON encoder that handles NumPy arrays.
    It encodes a NumPy array into a dictionary with a special key `__ndarray__`
    so our decoder can recognize it.
    """
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return {
                "__ndarray__": obj.tolist(),
                "dtype": obj.dtype.name,
                "shape": obj.shape,
            }
        elif isinstance(obj, slice):
            # Encode slices as dictionaries for JSON compatibility
            return {
                "__slice__": True,
                "start": obj.start,
                "stop": obj.stop,
                "step": obj.step
            }
        # Let the base class default method raise the TypeError for other types
        return super().default(obj)

# ===================================================================
# 2. CUSTOM JSON DECODER HOOK FOR NUMPY
# ===================================================================

def numpy_json_hook(dct):
    """
    A custom object_hook for json.load or json.loads.
    It looks for our special `__ndarray__` key and reconstructs the NumPy array.
    """
    if "__ndarray__" in dct:
        return np.array(dct["__ndarray__"], dtype=dct["dtype"]).reshape(dct["shape"])
    elif "__slice__" in dct:
        # Reconstruct a slice object from the dictionary
        return slice(dct["start"], dct["stop"], dct["step"])
    return dct

# ===================================================================
# 3. RECURSIVE DICTIONARY-TO-DATACLASS CONVERTER
# ===================================================================

def from_dict_to_dataclass(cls: Type[T], data: Any) -> T:
    """
    Recursively converts a dictionary to a dataclass instance.
    Handles nested dataclasses, lists of dataclasses, and optionals.
    """
    if data is None:
        return None
        
    if not dataclasses.is_dataclass(cls):
        # Handle lists of dataclasses
        origin = get_origin(cls)
        if origin is list:
            item_type = get_args(cls)[0]
            if dataclasses.is_dataclass(item_type):
                return [from_dict_to_dataclass(item_type, item) for item in data]
        # Handle unions (like Optional[...])
        if origin is Union:
            # Try to find a dataclass type in the Union arguments
            for arg_type in get_args(cls):
                if dataclasses.is_dataclass(arg_type) and isinstance(data, dict):
                    try:
                        return from_dict_to_dataclass(arg_type, data)
                    except (TypeError, KeyError):
                        continue # This dict doesn't match this dataclass type
            # If no dataclass matches, or it's not a dict, return data as is
            return data

        # If it's not a dataclass or a list/union of them, return data as is
        return data

    # This is a dataclass, so we process its fields
    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    constructor_args = {}
    for key, value in data.items():
        if key in field_types:
            field_type = field_types[key]
            # Recursively call this function for nested dataclasses or lists of them
            constructor_args[key] = from_dict_to_dataclass(field_type, value)
        else:
            # If a key from the dict is not in the dataclass, ignore it
            pass
            
    return cls(**constructor_args)


# ===================================================================
# 4. WRAPPER FUNCTIONS FOR SAVING AND LOADING
# ===================================================================

def save_config(config_obj: Any, filepath: str):
    """
    Serializes a dataclass object (even with NumPy arrays) to a JSON file.
    """
    # Convert the dataclass to a dictionary
    config_dict = dataclasses.asdict(config_obj)
    
    with open(filepath, 'w') as f:
        # Use our custom encoder to dump the dictionary to a JSON file
        json.dump(config_dict, f, cls=NumpyJSONEncoder, indent=4)

def load_config(filepath: str, config_class: Type[T]) -> T:
    """
    Loads a JSON file and deserializes it back into a dataclass object.
    """
    with open(filepath, 'r') as f:
        # Use our custom hook to load the JSON, reconstructing NumPy arrays
        data_dict = json.load(f, object_hook=numpy_json_hook)
    
    # Recursively convert the dictionary back to our nested dataclass structure
    config_obj = from_dict_to_dataclass(config_class, data_dict)
    return config_obj

def update_dataclass_recursively(obj, updates):
    """
    Recursively update a dataclass object with a dictionary of updates.
    Raise an error if an unknown field is encountered.
    """
    if isinstance(obj, dict):
        for key, value in updates.items():
            if key not in obj:
                raise KeyError(f"Invalid key for dict: '{key}'")
            if isinstance(obj[key], dict) and isinstance(value, dict):
                update_dataclass_recursively(obj[key], value)
            else:
                obj[key] = value

    elif hasattr(obj, '__dataclass_fields__'):
        fields = obj.__dataclass_fields__
        for key, value in updates.items():
            if key not in fields:
                raise KeyError(f"Invalid field for dataclass '{obj.__class__.__name__}': '{key}'")
            attr = getattr(obj, key)
            if isinstance(value, dict) and hasattr(attr, '__dataclass_fields__'):
                update_dataclass_recursively(attr, value)
            else:
                setattr(obj, key, value)
    else:
        raise TypeError("Object must be a dataclass or a dictionary")
    
def update_dicts_recursively(*dicts):
    """
    Recursively merges two or more dictionaries.
    Later dicts override earlier ones.
    """
    from collections.abc import Mapping

    def merge(a, b):
        result = dict(a)
        for key, b_val in b.items():
            a_val = result.get(key)
            if isinstance(a_val, Mapping) and isinstance(b_val, Mapping):
                result[key] = merge(a_val, b_val)
            else:
                result[key] = b_val
        return result

    result = {}
    for d in dicts:
        result = merge(result, d)
    return result