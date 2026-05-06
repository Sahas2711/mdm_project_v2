"""
Custom model loader to handle Keras version incompatibilities
"""
import h5py
import json
from pathlib import Path
from logger import get_logger

log = get_logger(__name__)

def load_h5_model_safe(model_path: Path):
    """
    Load H5 model with compatibility fixes for quantization_config
    """
    import tensorflow as tf
    from tensorflow import keras
    
    # First, try standard loading
    try:
        model = keras.models.load_model(str(model_path), compile=False)
        return model
    except (ValueError, TypeError) as e:
        if 'quantization_config' in str(e):
            log.warning(f"Model has quantization_config incompatibility, fixing...")
            return _load_with_config_fix(model_path)
        else:
            raise

def _load_with_config_fix(model_path: Path):
    """
    Load model by removing quantization_config from layer configs
    """
    import tensorflow as tf
    import tempfile
    import shutil
    
    # Create a temporary copy of the model file
    with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp_file:
        tmp_path = tmp_file.name
    
    try:
        # Copy the original file
        shutil.copy2(model_path, tmp_path)
        
        # Open and modify the HDF5 file
        with h5py.File(tmp_path, 'r+') as f:
            # Get model config
            if 'model_config' in f.attrs:
                config_str = f.attrs['model_config']
                if isinstance(config_str, bytes):
                    config_str = config_str.decode('utf-8')
                
                config = json.loads(config_str)
                
                # Recursively remove quantization_config from all layers
                config = _remove_quantization_config(config)
                
                # Save modified config back
                f.attrs['model_config'] = json.dumps(config)
        
        # Now load the modified model
        model = tf.keras.models.load_model(tmp_path, compile=False)
        return model
        
    finally:
        # Clean up temporary file
        try:
            Path(tmp_path).unlink()
        except:
            pass

def _remove_quantization_config(config):
    """
    Recursively remove quantization_config from layer configurations
    """
    if isinstance(config, dict):
        # Remove quantization_config if present
        if 'quantization_config' in config:
            del config['quantization_config']
        
        # Recursively process nested dictionaries
        for key, value in config.items():
            config[key] = _remove_quantization_config(value)
    
    elif isinstance(config, list):
        # Recursively process lists
        config = [_remove_quantization_config(item) for item in config]
    
    return config
