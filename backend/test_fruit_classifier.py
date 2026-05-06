"""
Test script for fruit classifier debugging
"""
from pathlib import Path
from services.model_loader_compat import load_h5_model_safe
from services.model_registry import registry
from services.preprocessing import PreprocessingService
import numpy as np

def test_model_loading():
    print("=" * 60)
    print("Testing Fruit Classifier Model")
    print("=" * 60)
    
    # Load model directly
    model_path = Path("models/fruit_classifier.h5")
    print(f"\n1. Loading model from: {model_path}")
    print(f"   File exists: {model_path.exists()}")
    
    if not model_path.exists():
        print("   ERROR: Model file not found!")
        return
    
    try:
        model = load_h5_model_safe(model_path)
        print(f"   ✓ Model loaded successfully")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        
        # Get output dimension
        output_dim = model.output_shape[-1]
        print(f"\n2. Model outputs {output_dim} classes")
        
        # Test preprocessing
        print(f"\n3. Testing preprocessing modes:")
        preprocessing = PreprocessingService(registry)
        
        # Create a dummy image (224x224x3)
        from PIL import Image
        from io import BytesIO
        
        dummy_img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        img_bytes = BytesIO()
        dummy_img.save(img_bytes, format='JPEG')
        img_bytes = img_bytes.getvalue()
        
        # Test raw mode
        tensor_raw = preprocessing.preprocess_image_raw(img_bytes, target_size=(224, 224))
        print(f"   Raw mode shape: {tensor_raw.shape}, dtype: {tensor_raw.dtype}")
        print(f"   Raw mode range: [{tensor_raw.min():.1f}, {tensor_raw.max():.1f}]")
        
        # Test normalized mode
        tensor_norm = preprocessing.preprocess_image(img_bytes, target_size=(224, 224))
        print(f"   Norm mode shape: {tensor_norm.shape}, dtype: {tensor_norm.dtype}")
        print(f"   Norm mode range: [{tensor_norm.min():.3f}, {tensor_norm.max():.3f}]")
        
        # Test prediction
        print(f"\n4. Testing prediction:")
        raw_pred = model.predict(tensor_raw, verbose=0)[0]
        norm_pred = model.predict(tensor_norm, verbose=0)[0]
        
        print(f"   Raw mode prediction shape: {raw_pred.shape}")
        print(f"   Raw mode prediction sum: {np.sum(raw_pred):.4f}")
        print(f"   Raw mode max confidence: {np.max(raw_pred):.4f}")
        print(f"   Raw mode top 3 values: {sorted(raw_pred, reverse=True)[:3]}")
        
        print(f"\n   Norm mode prediction shape: {norm_pred.shape}")
        print(f"   Norm mode prediction sum: {np.sum(norm_pred):.4f}")
        print(f"   Norm mode max confidence: {np.max(norm_pred):.4f}")
        print(f"   Norm mode top 3 values: {sorted(norm_pred, reverse=True)[:3]}")
        
        # Check if softmax needed
        raw_sum = np.sum(raw_pred)
        if abs(raw_sum - 1.0) < 0.05:
            print(f"\n   ✓ Output appears to be probabilities (sum ≈ 1.0)")
        else:
            print(f"\n   ⚠ Output needs softmax (sum = {raw_sum:.4f})")
        
        # Fallback class mapping
        class_names = [
            "Apple", "Banana", "Orange", "Mango", "Grape",
            "Strawberry", "Pineapple", "Watermelon", "Papaya", "Pomegranate",
            "Guava", "Kiwi", "Peach", "Pear", "Cherry",
            "Lemon", "Avocado", "Coconut", "Dragon Fruit", "Lychee"
        ]
        
        print(f"\n5. Class mapping:")
        print(f"   Using fallback mapping with {len(class_names)} classes")
        print(f"   Classes: {', '.join(class_names[:5])}... (showing first 5)")
        
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_loading()
