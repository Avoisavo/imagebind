#!/usr/bin/env python3
"""
ImageBind Prediction Script
Loads the ImageBind model from checkpoint and provides prediction capabilities
"""

import os
import torch
import argparse
from PIL import Image
import numpy as np
from typing import List, Dict, Optional, Union

from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType


class ImageBindPredictor:
    def __init__(self, checkpoint_path: str = "imagebind_huge.pth", device: str = None):
        """
        Initialize ImageBind predictor with checkpoint
        
        Args:
            checkpoint_path: Path to the .pth checkpoint file
            device: Device to run on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path
        
        # Initialize model
        self.model = imagebind_model.imagebind_huge(pretrained=False)
        self.model.eval()
        self.model.to(self.device)
        
        # Load checkpoint
        self._load_checkpoint()
        
    def _load_checkpoint(self):
        """Load model weights from checkpoint"""
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")
        
        print(f"Loading checkpoint from {self.checkpoint_path}...")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
            
        self.model.load_state_dict(state_dict, strict=False)
        print("Checkpoint loaded successfully!")
        
    def predict_image_to_text(self, image_paths: List[str], text_queries: List[str]) -> torch.Tensor:
        """
        Predict similarity between images and text queries
        
        Args:
            image_paths: List of image file paths
            text_queries: List of text queries
            
        Returns:
            Similarity matrix between images and text
        """
        # Load and transform data
        inputs = {
            ModalityType.VISION: data.load_and_transform_vision_data(image_paths, self.device),
            ModalityType.TEXT: data.load_and_transform_text(text_queries, self.device),
        }
        
        with torch.no_grad():
            embeddings = self.model(inputs)
            
        # Calculate similarity
        similarity = torch.softmax(
            embeddings[ModalityType.VISION] @ embeddings[ModalityType.TEXT].T, 
            dim=-1
        )
        
        return similarity
    
    def predict_audio_to_text(self, audio_paths: List[str], text_queries: List[str]) -> torch.Tensor:
        """
        Predict similarity between audio and text queries
        
        Args:
            audio_paths: List of audio file paths
            text_queries: List of text queries
            
        Returns:
            Similarity matrix between audio and text
        """
        inputs = {
            ModalityType.AUDIO: data.load_and_transform_audio_data(audio_paths, self.device),
            ModalityType.TEXT: data.load_and_transform_text(text_queries, self.device),
        }
        
        with torch.no_grad():
            embeddings = self.model(inputs)
            
        similarity = torch.softmax(
            embeddings[ModalityType.AUDIO] @ embeddings[ModalityType.TEXT].T, 
            dim=-1
        )
        
        return similarity
    
    def predict_image_to_audio(self, image_paths: List[str], audio_paths: List[str]) -> torch.Tensor:
        """
        Predict similarity between images and audio
        
        Args:
            image_paths: List of image file paths
            audio_paths: List of audio file paths
            
        Returns:
            Similarity matrix between images and audio
        """
        inputs = {
            ModalityType.VISION: data.load_and_transform_vision_data(image_paths, self.device),
            ModalityType.AUDIO: data.load_and_transform_audio_data(audio_paths, self.device),
        }
        
        with torch.no_grad():
            embeddings = self.model(inputs)
            
        similarity = torch.softmax(
            embeddings[ModalityType.VISION] @ embeddings[ModalityType.AUDIO].T, 
            dim=-1
        )
        
        return similarity
    
    def get_embeddings(self, inputs: Dict) -> Dict[str, torch.Tensor]:
        """
        Get embeddings for multiple modalities
        
        Args:
            inputs: Dictionary with modality keys and corresponding data
            
        Returns:
            Dictionary of embeddings for each modality
        """
        with torch.no_grad():
            embeddings = self.model(inputs)
        return embeddings
    
    def classify_image(self, image_path: str, class_names: List[str]) -> Dict[str, float]:
        """
        Classify an image using text labels
        
        Args:
            image_path: Path to image file
            class_names: List of class names to classify against
            
        Returns:
            Dictionary mapping class names to confidence scores
        """
        similarity = self.predict_image_to_text([image_path], class_names)
        scores = similarity[0].cpu().numpy()
        
        return {class_name: float(score) for class_name, score in zip(class_names, scores)}
    
    def find_most_similar_text(self, image_path: str, text_candidates: List[str], top_k: int = 3) -> List[tuple]:
        """
        Find the most similar text descriptions for an image
        
        Args:
            image_path: Path to image file
            text_candidates: List of text candidates
            top_k: Number of top results to return
            
        Returns:
            List of (text, score) tuples sorted by similarity
        """
        similarity = self.predict_image_to_text([image_path], text_candidates)
        scores = similarity[0].cpu().numpy()
        
        # Sort by score (descending)
        sorted_indices = np.argsort(scores)[::-1]
        
        results = []
        for idx in sorted_indices[:top_k]:
            results.append((text_candidates[idx], float(scores[idx])))
            
        return results


def main():
    parser = argparse.ArgumentParser(description="ImageBind Prediction Script")
    parser.add_argument("--checkpoint", default="imagebind_huge.pth", help="Path to checkpoint file")
    parser.add_argument("--device", default=None, help="Device to use (cuda/cpu)")
    parser.add_argument("--mode", choices=["classify", "similarity", "embeddings"], 
                       default="classify", help="Prediction mode")
    parser.add_argument("--image", help="Path to image file")
    parser.add_argument("--text", nargs="+", help="Text queries")
    parser.add_argument("--audio", nargs="+", help="Audio file paths")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top results")
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = ImageBindPredictor(args.checkpoint, args.device)
    
    if args.mode == "classify" and args.image and args.text:
        print(f"Classifying image: {args.image}")
        results = predictor.classify_image(args.image, args.text)
        
        print("\nClassification Results:")
        for class_name, score in results.items():
            print(f"{class_name}: {score:.4f}")
            
    elif args.mode == "similarity":
        if args.image and args.text:
            print("Computing image-text similarity...")
            similarity = predictor.predict_image_to_text([args.image], args.text)
            print(f"Similarity matrix:\n{similarity}")
            
        elif args.audio and args.text:
            print("Computing audio-text similarity...")
            similarity = predictor.predict_audio_to_text(args.audio, args.text)
            print(f"Similarity matrix:\n{similarity}")
            
        elif args.image and args.audio:
            print("Computing image-audio similarity...")
            similarity = predictor.predict_image_to_audio([args.image], args.audio)
            print(f"Similarity matrix:\n{similarity}")
            
    elif args.mode == "embeddings":
        inputs = {}
        if args.image:
            inputs[ModalityType.VISION] = data.load_and_transform_vision_data([args.image], predictor.device)
        if args.text:
            inputs[ModalityType.TEXT] = data.load_and_transform_text(args.text, predictor.device)
        if args.audio:
            inputs[ModalityType.AUDIO] = data.load_and_transform_audio_data(args.audio, predictor.device)
            
        embeddings = predictor.get_embeddings(inputs)
        print("Embeddings shape:")
        for modality, embedding in embeddings.items():
            print(f"{modality}: {embedding.shape}")


if __name__ == "__main__":
    # Example usage
    print("ImageBind Prediction Script")
    print("=" * 50)
    
    # You can run this script with command line arguments, or use it programmatically
    # Example programmatic usage:
    
    predictor = ImageBindPredictor()
    
    # Example 1: Classify an image
    print("\nExample 1: Image Classification")
    print("-" * 30)
    
    # You would replace these with actual file paths
    image_path = "path/to/your/image.jpg"  # Replace with actual image path
    class_names = ["a dog", "a cat", "a bird", "a car", "a person"]
    
    if os.path.exists(image_path):
        results = predictor.classify_image(image_path, class_names)
        print("Classification results:")
        for class_name, score in results.items():
            print(f"{class_name}: {score:.4f}")
    else:
        print(f"Image file not found: {image_path}")
        print("Please provide a valid image path to test classification")
    
    # Example 2: Find similar text descriptions
    print("\nExample 2: Find Similar Text Descriptions")
    print("-" * 40)
    
    text_candidates = [
        "a dog running in the park",
        "a cat sleeping on a couch", 
        "a bird flying in the sky",
        "a car driving on the road",
        "a person walking in the street"
    ]
    
    if os.path.exists(image_path):
        similar_texts = predictor.find_most_similar_text(image_path, text_candidates, top_k=3)
        print("Most similar text descriptions:")
        for text, score in similar_texts:
            print(f"{text}: {score:.4f}")
    else:
        print("Please provide a valid image path to test text similarity")
    
    print("\nTo use this script with command line arguments:")
    print("python predict_with_imagebind.py --mode classify --image path/to/image.jpg --text 'a dog' 'a cat' 'a bird'")
    print("python predict_with_imagebind.py --mode similarity --image path/to/image.jpg --text 'a dog' 'a cat'") 