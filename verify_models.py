"""
Verification Script - Test if all models load correctly
Run this before launching the Streamlit app
"""

import os
import sys
import joblib

try:
    from sklearn.exceptions import InconsistentVersionWarning
    import warnings
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass

def check_models():
    """Verify all model files exist and can be loaded"""
    
    print("=" * 60)
    print("Customer Segment Intelligence - Model Verification")
    print("=" * 60)
    print()
    
    required_files = [
        'imputer.joblib',
        'scaler.joblib',
        'pca.joblib',
        'final_model.joblib'
    ]
    
    missing_files = []
    loaded_models = {}
    
    # Check file existence
    print("Checking for model files...")
    for filename in required_files:
        if os.path.exists(filename):
            print(f"OK Found: {filename}")
        else:
            print(f"ERROR Missing: {filename}")
            missing_files.append(filename)
    
    if missing_files:
        print()
        print("ERROR: Missing model files!")
        print(f"Missing: {', '.join(missing_files)}")
        print()
        print("Please ensure all model files are in the current directory:")
        for f in required_files:
            print(f"  - {f}")
        return False
    
    print()
    print("Attempting to load models...")
    
    try:
        # Load each model
        imputer = joblib.load('imputer.joblib')
        print(f"OK Loaded imputer: {type(imputer).__name__}")
        loaded_models['imputer'] = imputer
        
        scaler = joblib.load('scaler.joblib')
        print(f"OK Loaded scaler: {type(scaler).__name__}")
        loaded_models['scaler'] = scaler
        
        pca = joblib.load('pca.joblib')
        print(f"OK Loaded PCA: {type(pca).__name__}")
        loaded_models['pca'] = pca
        
        kmeans = joblib.load('final_model.joblib')
        print(f"OK Loaded KMeans: {type(kmeans).__name__}")
        loaded_models['kmeans'] = kmeans
        
    except Exception as e:
        print()
        print(f"ERROR: Failed to load models - {str(e)}")
        return False
    
    print()
    print("=" * 60)
    print("All models loaded successfully.")
    print("=" * 60)
    print()
    
    # Display model info
    print("Model Information:")
    print(f"  Imputer: {type(loaded_models['imputer']).__name__} (strategy: median)")
    print(f"  Scaler: {type(loaded_models['scaler']).__name__}")
    print(f"  PCA: {type(loaded_models['pca']).__name__} - {loaded_models['pca'].n_components_} components")
    print(f"  KMeans: {type(loaded_models['kmeans']).__name__} - {loaded_models['kmeans'].n_clusters} clusters")
    print()
    print("Ready to launch the Streamlit app.")
    print()
    print("To start the application, run:")
    print("  streamlit run app.py")
    print()
    
    return True

if __name__ == "__main__":
    success = check_models()
    sys.exit(0 if success else 1)
