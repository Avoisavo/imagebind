#!/usr/bin/env python3
"""
Quick script to run IEMOCAP evaluation
"""

import sys
import os

# Add current directory to Python path
sys.path.insert(0, os.getcwd())

try:
    from iemocap_imagebind_evaluation import main_evaluation, kfold_evaluation
    
    print("🚀 Running IEMOCAP Emotion Recognition Evaluation")
    print("="*60)
    
    # Run main evaluation
    results = main_evaluation()
    
    # Ask for k-fold validation
    print("\n" + "="*60)
    print("📊 Optional: K-fold Cross Validation")
    print("This will take longer but provides more robust results")
    response = input("Run 5-fold cross validation? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        print("\n🔄 Running K-fold cross validation...")
        kfold_results = kfold_evaluation(k=5)
    else:
        print("⏭️ Skipping K-fold validation")
    
    print("\n🎉 Evaluation completed successfully!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nMake sure you have:")
    print("1. ImageBind installed and working")
    print("2. IEMOCAP processed data in iemocap_processed/")
    print("3. All required Python packages")
    import traceback
    traceback.print_exc()