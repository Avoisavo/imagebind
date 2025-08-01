#!/usr/bin/env python3
"""
Minimal Working ImageBind Example for M1 Mac
Demonstrates how to use the ImageBind model for predictions
"""

import torch
import os
from PIL import Image
import numpy as np

def load_model():
    """Load the ImageBind model from checkpoint"""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Import model directly to avoid problematic imports
    import sys
    sys.path.append('.')
    
    from imagebind.models.imagebind_model import ImageBindModel, ModalityType
    
    # Initialize model
    model = ImageBindModel()
    model.eval()
    model.to(device)
    
    # Load checkpoint
    print("Loading checkpoint from imagebind_huge.pth...")
    checkpoint = torch.load("imagebind_huge.pth", map_location=device)
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict, strict=False)
    print("Model loaded successfully!")
    
    return model, device, ModalityType

def simple_text_transform(text_list, device):
    """Simple text transformation"""
    from imagebind.models.multimodal_preprocessors import SimpleTokenizer
    from imagebind.data import return_bpe_path
    
    tokenizer = SimpleTokenizer(bpe_path=return_bpe_path())
    tokens = [tokenizer(t).unsqueeze(0).to(device) for t in text_list]
    tokens = torch.cat(tokens, dim=0)
    return tokens

def simple_image_transform(image_paths, device):
    """Simple image transformation"""
    from torchvision import transforms
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])
    
    # Load and transform images
    images = []
    for image_path in image_paths:
        if os.path.exists(image_path):
            pil_image = Image.open(image_path).convert("RGB")
            tensor_image = transform(pil_image).to(device)
            images.append(tensor_image)
        else:
            print(f"Warning: Image file not found: {image_path}")
            # Create a dummy image if file doesn't exist
            dummy_image = torch.randn(3, 224, 224).to(device)
            images.append(dummy_image)
    
    return torch.stack(images, dim=0)

def test_text_similarity(model, device, ModalityType):
    """Test text-to-text similarity"""
    print("\n" + "="*50)
    print("TEST: Text-to-Text Similarity")
    print("="*50)
    
    text_list = [
        "A dog running in the park",
        "A cat sleeping on a couch", 
        "A bird flying in the sky",
        "A car driving on the road",
        "A person walking in the street"
    ]
    
    # Transform text
    text_tokens = simple_text_transform(text_list, device)
    
    # Create inputs
    inputs = {ModalityType.TEXT: text_tokens}
    
    # Get embeddings
    with torch.no_grad():
        embeddings = model(inputs)
    
    # Calculate similarity
    text_embeddings = embeddings[ModalityType.TEXT]
    similarity_matrix = torch.softmax(text_embeddings @ text_embeddings.T, dim=-1)
    
    print("Text similarity matrix:")
    print(similarity_matrix)
    
    # Show most similar pairs
    print("\nMost similar text pairs:")
    for i in range(len(text_list)):
        for j in range(i+1, len(text_list)):
            similarity = similarity_matrix[i, j].item()
            print(f"'{text_list[i]}' <-> '{text_list[j]}': {similarity:.4f}")

def test_image_classification(model, device, ModalityType, image_path=None):
    """Test image classification"""
    print("\n" + "="*50)
    print("TEST: Image Classification")
    print("="*50)
    
    # Class names for classification
    class_names = [
        "a dog",
        "a cat", 
        "a bird",
        "a car",
        "a person",
        "a tree",
        "a building",
        "a flower"
    ]
    
    # Use provided image path or create dummy data
    if image_path and os.path.exists(image_path):
        image_paths = [image_path]
        print(f"Using image: {image_path}")
    else:
        print("No valid image provided, using dummy data for demonstration")
        image_paths = ["dummy_image.jpg"]  # Will be handled by transform function
    
    # Transform data
    image_data = simple_image_transform(image_paths, device)
    text_tokens = simple_text_transform(class_names, device)
    
    # Create inputs
    inputs = {
        ModalityType.VISION: image_data,
        ModalityType.TEXT: text_tokens
    }
    
    # Get embeddings
    with torch.no_grad():
        embeddings = model(inputs)
    
    # Calculate similarity
    vision_embeddings = embeddings[ModalityType.VISION]
    text_embeddings = embeddings[ModalityType.TEXT]
    similarity = torch.softmax(vision_embeddings @ text_embeddings.T, dim=-1)
    
    # Get predictions
    predictions = similarity[0]  # First image
    
    print("\nClassification results:")
    for i, class_name in enumerate(class_names):
        confidence = predictions[i].item()
        print(f"{class_name}: {confidence:.4f}")
    
    # Find best match
    best_idx = int(torch.argmax(predictions).item())
    best_class = class_names[best_idx]
    best_confidence = predictions[best_idx].item()
    
    print(f"\nBest match: {best_class} (confidence: {best_confidence:.4f})")

def main():
    print("ImageBind Minimal Working Example for M1 Mac")
    print("="*50)
    
    try:
        # Load model
        model, device, ModalityType = load_model()
        
        # Run tests
        test_text_similarity(model, device, ModalityType)
        test_image_classification(model, device, ModalityType)
        
        print("\n" + "="*50)
        print("All tests completed!")
        print("="*50)
        
        print("\nYour ImageBind model is ready for predictions!")
        print("\nTo use with your own images:")
        print("test_image_classification(model, device, ModalityType, 'path/to/your/image.jpg')")
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure imagebind_huge.pth is in the current directory")
        print("2. Install required dependencies: pip install torch torchvision pillow")
        print("3. For M1 Mac, ensure you have PyTorch with MPS support")

if __name__ == "__main__":
    main() 