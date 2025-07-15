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
import dataclasses
import json
from typing import Type, TypeVar, Any, get_origin, get_args, Union

# Assume NumpyJSONEncoder, numpy_json_hook, and all your config
# dataclasses (PCAConfig, AlternativeSurrogateConfig, etc.) are defined
# as in the previous examples.

T = TypeVar('T')

def from_dict_to_dataclass(cls: Type[T], data: Any) -> T:
    """
    Recursively converts a dictionary to a dataclass instance.
    This version is metadata-aware and can correctly deserialize fields
    that are Unions of different dataclass types.
    """
    if data is None:
        return None

    # Handle lists of items
    origin = get_origin(cls)
    if origin is list:
        item_type = get_args(cls)[0]
        return [from_dict_to_dataclass(item_type, item) for item in data]
    
    # The main logic is for when cls is a dataclass
    if not dataclasses.is_dataclass(cls):
        # If it's not a list or a dataclass (e.g., int, str, or a simple Union
        # like Optional[str]), return the data as is.
        return data

    # --- This is the core of the new logic ---
    constructor_args = {}
    for f in dataclasses.fields(cls):
        # Check if the key exists in the input data dictionary
        if f.name not in data:
            continue
        
        field_value = data[f.name]
        field_type = f.type
        metadata = f.metadata

        # --- Dynamic Type Resolution using Metadata ---
        # Check if this field is a dynamic Union managed by our system
        if "dynamic_class_map" in metadata and isinstance(field_value, dict):
            type_key = metadata.get("type_key", "type")
            
            if type_key not in field_value:
                raise ValueError(
                    f"Dictionary for dynamic field '{f.name}' is missing the "
                    f"discriminator key '{type_key}'."
                )
            
            type_string = field_value[type_key]
            class_map = metadata["dynamic_class_map"]

            if type_string not in class_map:
                raise TypeError(
                    f"Unknown type '{type_string}' for dynamic field '{f.name}'. "
                    f"Valid types are: {list(class_map.keys())}"
                )
            
            # We've determined the specific class. Now use it for the recursive call.
            TargetClass = class_map[type_string]
            constructor_args[f.name] = from_dict_to_dataclass(TargetClass, field_value)
        else:
            # --- Standard Recursive Call ---
            # If it's not a special dynamic field, proceed as normal.
            constructor_args[f.name] = from_dict_to_dataclass(field_type, field_value)
            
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

from typing import Dict, Any, Type, Union, Literal, Optional
import copy

from dataclasses import dataclass, field, is_dataclass

def update_dataclass_recursively(obj: Any, updates: Dict[str, Any]):
    """
    (Helper function) Recursively updates a dataclass object in-place,
    discovering how to handle dynamic type switching from field metadata.
    """
    if not is_dataclass(obj):
        raise TypeError(f"Target object for update must be a dataclass, but got {type(obj)}.")

    fields = obj.__dataclass_fields__

    for key, value in updates.items():
        if key not in fields:
            raise KeyError(f"Invalid field '{key}' for dataclass '{obj.__class__.__name__}'.")

        field_obj = fields[key]
        metadata = field_obj.metadata

        # --- Dynamic Type Switching Logic ---
        # Check if this field is configured for dynamic switching via metadata.
        if "dynamic_class_map" in metadata and isinstance(value, dict):
            type_key = metadata.get("type_key", "type") # Default to 'type'
            
            if type_key in value:
                type_string = value[type_key]
                class_map = metadata["dynamic_class_map"]

                if type_string not in class_map:
                    raise ValueError(f"Unknown type '{type_string}' for field '{key}'. Valid types are: {list(class_map.keys())}")

                TargetClass = class_map[type_string]
                current_attr = getattr(obj, key)
                
                # If the current attribute's type is incorrect, swap it out
                # with a default instance of the correct new type.
                if not isinstance(current_attr, TargetClass):
                    setattr(obj, key, TargetClass())

        # --- Standard Recursive Update ---
        current_attr = getattr(obj, key)
        if is_dataclass(current_attr) and isinstance(value, dict):
            # Recurse into the nested dataclass
            update_dataclass_recursively(current_attr, value)
        else:
            # Base case: assign the final value
            setattr(obj, key, value)


def create_dynamic_config(base_config: Any, param_updates: Dict[str, Any]) -> Any:
    """
    Creates a new config object by applying updates to a base config.

    It handles nested dataclasses and discovers how to dynamically switch the
    type of a field by inspecting the `metadata` of the dataclass fields.
    The metadata should contain a 'dynamic_class_map' key.

    Args:
        base_config: The starting dataclass object.
        param_updates: A nested dictionary of updates to apply.

    Returns:
        A new, deeply copied dataclass object with the updates applied.
    """
    new_config = copy.deepcopy(base_config)
    _update_recursively_from_metadata(new_config, param_updates)
    return new_config
    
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