#!/usr/bin/env python3
"""
Test script to verify the Enhanced ImageBind IEMOCAP setup works correctly
without running the full training pipeline.
"""

import torch
import os
from pathlib import Path
from enhanced_imagebind_iemocap import IEMOCAPDataParser, FixedEnhancedImageBindClassifier

def test_data_parser():
    """Test the IEMOCAP data parser"""
    print("🧪 Testing IEMOCAP Data Parser...")
    
    base_path = "/Users/zwavo/NO_DELETE/IEMOCAP_full_release"
    if not os.path.exists(base_path):
        print(f"❌ IEMOCAP path not found: {base_path}")
        return False
    
    parser = IEMOCAPDataParser(base_path)
    
    # Test parsing a single session
    session1_path = Path(base_path) / "Session1"
    if session1_path.exists():
        print("  📂 Testing Session1 data parsing...")
        session_data = parser.load_session_data(str(session1_path))
        print(f"  ✅ Parsed {len(session_data)} samples from Session1")
        
        if len(session_data) > 0:
            sample = session_data[0]
            print(f"  📄 Sample data keys: {list(sample.keys())}")
            print(f"  📝 Sample text: '{sample['text'][:50]}...'")
            print(f"  😊 Sample emotion: {sample['emotion']}")
        
        return True
    else:
        print(f"❌ Session1 not found in {base_path}")
        return False

def test_enhanced_models():
    """Test the enhanced model classes"""
    print("\n🧪 Testing Enhanced Models...")
    
    device = "cpu"
    batch_size = 2
    embed_dim = 1024
    num_classes = 4
    
    # Create sample data
    sample_features = {
        torch.tensor([[1.0]]).to(device): torch.randn(batch_size, embed_dim).to(device)  # TEXT modality
    }
    
    # Test different model configurations
    configs = [
        {"fusion_type": "attention", "use_self_attention": True},
        {"fusion_type": "attention", "use_self_attention": False},
        {"fusion_type": "concat", "use_self_attention": True},
        {"fusion_type": "concat", "use_self_attention": False},
    ]
    
    for i, config in enumerate(configs):
        print(f"  🔍 Testing config {i+1}: {config}")
        
        try:
            model = FixedEnhancedImageBindClassifier(
                fusion_type=config["fusion_type"],
                use_self_attention=config["use_self_attention"],
                num_classes=num_classes,
                embed_dim=embed_dim
            ).to(device)
            
            model.eval()
            with torch.no_grad():
                # Use proper ModalityType for testing
                from imagebind.models.imagebind_model import ModalityType
                test_features = {ModalityType.TEXT: torch.randn(batch_size, embed_dim).to(device)}
                outputs = model(test_features)
                
                print(f"    ✅ Output shape: {outputs['logits'].shape}")
                assert outputs['logits'].shape == (batch_size, num_classes)
                
        except Exception as e:
            print(f"    ❌ Error: {e}")
            return False
    
    print("  ✅ All model configurations work correctly!")
    return True

def test_imagebind_imports():
    """Test ImageBind imports"""
    print("\n🧪 Testing ImageBind Imports...")
    
    try:
        from imagebind import data
        from imagebind.models import imagebind_model
        from imagebind.models.imagebind_model import ModalityType
        print("  ✅ ImageBind imports successful")
        
        # Test basic ImageBind functionality
        print("  🔍 Testing ImageBind model loading...")
        device = "cpu"
        model = imagebind_model.imagebind_huge(pretrained=True)
        model.eval().to(device)
        print("  ✅ ImageBind model loaded successfully")
        
        # Test text processing
        print("  🔍 Testing text processing...")
        sample_texts = ["Hello world", "This is a test"]
        text_data = {ModalityType.TEXT: data.load_and_transform_text(sample_texts, device)}
        
        with torch.no_grad():
            embeddings = model(text_data)
            print(f"  ✅ Text embeddings shape: {embeddings[ModalityType.TEXT].shape}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ ImageBind error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Enhanced ImageBind IEMOCAP Setup Test")
    print("="*50)
    
    # Test 1: ImageBind imports and basic functionality
    if not test_imagebind_imports():
        print("\n❌ ImageBind setup failed. Please check your environment.")
        return
    
    # Test 2: Enhanced model classes
    if not test_enhanced_models():
        print("\n❌ Enhanced model setup failed.")
        return
    
    # Test 3: Data parser
    if not test_data_parser():
        print("\n❌ Data parser failed. Please check IEMOCAP path.")
        return
    
    print("\n🎉 ALL TESTS PASSED!")
    print("✅ Your setup is ready for the full training pipeline.")
    print("\n💡 To run the full training, execute:")
    print("   python enhanced_imagebind_iemocap.py")

if __name__ == "__main__":
    main()