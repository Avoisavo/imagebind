#!/usr/bin/env python3
"""
Enhanced ImageBind IEMOCAP Launcher Script

This script uses the configuration from config.py to run the enhanced ImageBind
emotion recognition pipeline with customizable parameters.
"""

import sys
import os
import torch

# Import configuration
try:
    from config import *
except ImportError:
    print("❌ Could not import config.py. Make sure it's in the same directory.")
    sys.exit(1)

# Update device setting
device = "cpu" if FORCE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")

def check_requirements():
    """Check if all requirements are met"""
    print("🔍 Checking requirements...")
    
    # Check IEMOCAP path
    if not os.path.exists(IEMOCAP_BASE_PATH):
        print(f"❌ IEMOCAP path not found: {IEMOCAP_BASE_PATH}")
        print("💡 Update IEMOCAP_BASE_PATH in config.py")
        return False
    
    # Check ImageBind
    try:
        from imagebind import data
        from imagebind.models import imagebind_model
        print("✅ ImageBind available")
    except ImportError:
        print("❌ ImageBind not available")
        print("💡 Install ImageBind: pip install git+https://github.com/facebookresearch/ImageBind.git")
        return False
    
    # Check other dependencies
    try:
        import sklearn
        import matplotlib
        import seaborn
        print("✅ All dependencies available")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        return False
    
    return True

def run_test():
    """Run the test setup"""
    print("🧪 Running setup test...")
    os.system("python test_setup.py")

def run_training():
    """Run the full training pipeline"""
    print("🚀 Starting Enhanced ImageBind IEMOCAP Training...")
    
    # Import the main functions
    from enhanced_imagebind_iemocap import (
        IEMOCAPDataParser, IEMOCAPDataset, FixedEnhancedImageBindClassifier,
        extract_features_batch, train_simple_model, train_enhanced_model,
        evaluate_model, split_dataset
    )
    from imagebind.models import imagebind_model
    from imagebind.models.imagebind_model import ModalityType
    import torch.nn as nn
    import json
    
    # Load ImageBind model
    print("1. 📥 Loading ImageBind model...")
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval().to(device)
    print("✅ ImageBind model loaded.")
    
    # Parse IEMOCAP data
    print("\n2. 📂 Parsing IEMOCAP data...")
    parser = IEMOCAPDataParser(IEMOCAP_BASE_PATH)
    all_data = parser.load_all_data()
    
    if len(all_data) == 0:
        print("❌ No data found! Check the IEMOCAP path in config.py")
        return
    
    # Apply test mode if enabled
    if TEST_MODE:
        print(f"🧪 Test mode: Using only {TEST_SAMPLES} samples")
        all_data = all_data[:TEST_SAMPLES]
    
    # Create dataset and split
    full_dataset = IEMOCAPDataset(all_data)
    train_dataset, test_dataset = split_dataset(full_dataset, TRAIN_TEST_SPLIT)
    
    print(f"📊 Dataset split:")
    print(f"   Training samples: {len(train_dataset.data)}")
    print(f"   Test samples: {len(test_dataset.data)}")
    
    # Extract features
    print("\n3. 🔍 Extracting ImageBind features...")
    train_texts = train_dataset.get_texts()
    test_texts = test_dataset.get_texts()
    train_labels = torch.tensor(train_dataset.get_emotion_labels()).to(device)
    test_labels = torch.tensor(test_dataset.get_emotion_labels()).to(device)
    
    train_features = extract_features_batch(model, train_texts, BATCH_SIZE).to(device)
    test_features = extract_features_batch(model, test_texts, BATCH_SIZE).to(device)
    
    print(f"✅ Training features: {train_features.shape}")
    print(f"✅ Test features: {test_features.shape}")
    
    # Determine number of classes
    unique_emotions = set(train_dataset.get_emotions() + test_dataset.get_emotions())
    num_classes = len(unique_emotions)
    print(f"📊 Number of emotion classes: {num_classes}")
    
    # Create and train models
    print(f"\n4. 🤖 Creating and training models...")
    results = {}
    
    # Baseline model
    if MODELS_TO_TRAIN['baseline']:
        print("\n🏋️ Training baseline model...")
        baseline_model = nn.Sequential(
            nn.Linear(EMBED_DIM, EMBED_DIM // 2), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(EMBED_DIM // 2, EMBED_DIM // 4), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(EMBED_DIM // 4, num_classes)
        ).to(device)
        
        train_simple_model(baseline_model, train_features, train_labels, "Baseline", NUM_EPOCHS)
        baseline_accuracy = evaluate_model(baseline_model, test_features, test_labels, "Baseline")
        results['baseline'] = baseline_accuracy
    
    # Enhanced attention model
    if MODELS_TO_TRAIN['enhanced_attention']:
        print("\n🏋️ Training enhanced attention model...")
        enhanced_attention = FixedEnhancedImageBindClassifier(
            fusion_type="attention", use_self_attention=True, num_classes=num_classes
        ).to(device)
        
        train_enhanced_model(enhanced_attention, train_features, train_labels, "Enhanced Attention", NUM_EPOCHS)
        attention_accuracy = evaluate_model(enhanced_attention, test_features, test_labels, "Enhanced Attention", enhanced=True)
        results['enhanced_attention'] = attention_accuracy
    
    # Enhanced concat model
    if MODELS_TO_TRAIN['enhanced_concat']:
        print("\n🏋️ Training enhanced concat model...")
        enhanced_concat = FixedEnhancedImageBindClassifier(
            fusion_type="concat", use_self_attention=False, num_classes=num_classes
        ).to(device)
        
        train_enhanced_model(enhanced_concat, train_features, train_labels, "Enhanced Concat", NUM_EPOCHS)
        concat_accuracy = evaluate_model(enhanced_concat, test_features, test_labels, "Enhanced Concat", enhanced=True)
        results['enhanced_concat'] = concat_accuracy
    
    # Results comparison
    print("\n" + "="*60)
    print("📈 FINAL RESULTS")
    print("="*60)
    
    print(f"{'Model':<20} {'Accuracy':<12} {'Improvement':<12}")
    print("-" * 50)
    
    baseline_acc = results.get('baseline', 0)
    if baseline_acc > 0:
        print(f"{'BASELINE':<20} {baseline_acc:<12.4f} {'---':<12}")
    
    for model_name, accuracy in results.items():
        if model_name != 'baseline' and baseline_acc > 0:
            improvement = accuracy - baseline_acc
            print(f"{model_name:<20} {accuracy:<12.4f} {improvement:+.4f}")
        elif model_name != 'baseline':
            print(f"{model_name:<20} {accuracy:<12.4f} {'N/A':<12}")
    
    print("\n🎯 EVALUATION COMPLETE!")
    
    # Save results
    if SAVE_RESULTS:
        results_data = {
            'config': {
                'num_epochs': NUM_EPOCHS,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'train_test_split': TRAIN_TEST_SPLIT,
                'embed_dim': EMBED_DIM,
                'num_attention_heads': NUM_ATTENTION_HEADS,
                'dropout_rate': DROPOUT_RATE,
            },
            'dataset_info': {
                'total_samples': len(all_data),
                'train_samples': len(train_dataset.data),
                'test_samples': len(test_dataset.data),
                'num_classes': num_classes,
                'emotion_classes': sorted(unique_emotions)
            },
            'model_results': results,
            'improvements': {
                name: acc - baseline_acc 
                for name, acc in results.items() 
                if name != 'baseline' and baseline_acc > 0
            }
        }
        
        with open(RESULTS_FILE, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"💾 Results saved to '{RESULTS_FILE}'")

def main():
    """Main launcher function"""
    print("🚀 Enhanced ImageBind IEMOCAP Launcher")
    print("="*50)
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "test":
            if not check_requirements():
                sys.exit(1)
            run_test()
            return
        elif command == "train":
            if not check_requirements():
                sys.exit(1)
            run_training()
            return
        elif command == "check":
            check_requirements()
            return
        else:
            print(f"❌ Unknown command: {command}")
    
    # Interactive mode
    print("\nSelect an option:")
    print("1. ✅ Check requirements")
    print("2. 🧪 Run setup test")
    print("3. 🚀 Run full training")
    print("4. ❌ Exit")
    
    try:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            check_requirements()
        elif choice == "2":
            if check_requirements():
                run_test()
        elif choice == "3":
            if check_requirements():
                run_training()
        elif choice == "4":
            print("👋 Goodbye!")
        else:
            print("❌ Invalid choice")
            
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")

if __name__ == "__main__":
    main()