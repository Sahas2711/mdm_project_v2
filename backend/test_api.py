"""
Quick test script to verify all backend endpoints
Run after starting the backend: uvicorn main:app --reload --port 8000
"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    print("\n=== Testing /health ===")
    try:
        response = requests.get(f"{BASE_URL}/health")
        data = response.json()
        print(f"Status: {response.status_code}")
        print(f"Models loaded: {data.get('models_loaded')}/{data.get('models_total')}")
        print(f"App version: {data.get('app_version')}")
        print("\nModel status:")
        for model in data.get('models', []):
            status = "✓" if model['loaded'] else "✗"
            print(f"  {status} {model['name']}: {model.get('error') or 'OK'}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_model_metadata():
    print("\n=== Testing /model-metadata ===")
    try:
        response = requests.get(f"{BASE_URL}/model-metadata")
        data = response.json()
        print(f"Status: {response.status_code}")
        print(f"Feature columns: {len(data.get('feature_columns', []))}")
        print(f"Label encoders: {list(data.get('label_encoders', {}).keys())}")
        print(f"Available models: {len(data.get('available_models', []))}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_predict():
    print("\n=== Testing /predict ===")
    try:
        payload = {"min_price": 1200.0, "max_price": 1800.0}
        response = requests.post(f"{BASE_URL}/predict", json=payload)
        data = response.json()
        print(f"Status: {response.status_code}")
        print(f"Model used: {data.get('model_used')}")
        print(f"Prediction: {data.get('prediction')}")
        print(f"Recommendation: {data.get('recommendation')}")
        print(f"Confidence: {data.get('confidence')}")
        print(f"Latency: {data.get('latency_ms')} ms")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_cluster():
    print("\n=== Testing /cluster ===")
    try:
        payload = {"min_price": 1200.0, "max_price": 1800.0}
        response = requests.post(f"{BASE_URL}/cluster", json=payload)
        data = response.json()
        print(f"Status: {response.status_code}")
        print(f"Cluster ID: {data.get('cluster_id')}")
        print(f"Distance to center: {data.get('distance_to_center')}")
        print(f"Explanation: {data.get('cluster_explanation')}")
        print(f"Latency: {data.get('latency_ms')} ms")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_compare_models():
    print("\n=== Testing /compare-models ===")
    try:
        payload = {"min_price": 1200.0, "max_price": 1800.0}
        response = requests.post(f"{BASE_URL}/compare-models", json=payload)
        data = response.json()
        print(f"Status: {response.status_code}")
        print(f"Models compared: {len(data.get('models', []))}")
        for model in data.get('models', []):
            if model.get('status') == 'success':
                print(f"  ✓ {model['model_name']}: {model['recommendation']} (conf: {model['confidence']:.2f})")
            else:
                print(f"  ✗ {model['model_name']}: {model.get('error')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Backend API Test Suite")
    print("=" * 60)
    
    results = []
    results.append(("Health Check", test_health()))
    results.append(("Model Metadata", test_model_metadata()))
    results.append(("Crop Price Prediction", test_predict()))
    results.append(("Clustering", test_cluster()))
    results.append(("Model Comparison", test_compare_models()))
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, p in results if p)
    print(f"\nTotal: {passed_count}/{len(results)} tests passed")
    
    if passed_count == len(results):
        print("\n🎉 All tests passed! Backend is working correctly.")
    else:
        print("\n⚠️ Some tests failed. Check the errors above.")
