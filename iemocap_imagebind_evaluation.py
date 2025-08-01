#!/usr/bin/env python3
"""
IEMOCAP Emotion Recognition with Enhanced ImageBind
Real dataset evaluation comparing baseline vs enhanced models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import KFold
import pandas as pd
from collections import Counter
import math

# Import ImageBind
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

print("🚀 IEMOCAP Emotion Recognition with Enhanced ImageBind")
print("="*70)

# Set device
device = "cpu"  # Using CPU for compatibility
print(f"✅ Device: {device}")

# === STEP 1: Load ImageBind Model ===
print("\n📥 Loading ImageBind Model...")
imagebind_base_model = imagebind_model.imagebind_huge(pretrained=True)
imagebind_base_model.eval().to(device)
print("✅ ImageBind model loaded successfully!")

# === STEP 2: IEMOCAP Data Loader ===
class IEMOCAPDataset:
    """IEMOCAP dataset loader for multimodal emotion recognition"""
    
    def __init__(self, json_path: str, root_dir: str = ""):
        self.root_dir = root_dir
        self.data = self.load_data(json_path)
        self.emotion_mapping = self.create_emotion_mapping()
        self.valid_emotions = set(self.emotion_mapping.keys()) - {'xxx'}  # Exclude unknown
        
        # Filter data to only include valid emotions
        self.data = [item for item in self.data if item['emotion'] in self.valid_emotions]
        
        print(f"📊 Loaded {len(self.data)} samples with valid emotions")
        self.print_emotion_distribution()
    
    def load_data(self, json_path: str) -> List[Dict]:
        """Load IEMOCAP processed data"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data
    
    def create_emotion_mapping(self) -> Dict[str, int]:
        """Map IEMOCAP emotion codes to class indices"""
        return {
            'neu': 0,  # neutral
            'ang': 1,  # anger
            'sad': 2,  # sadness
            'fru': 3,  # frustration
            'xxx': 4   # unknown (will be filtered out)
        }
    
    def print_emotion_distribution(self):
        """Print emotion distribution in the dataset"""
        emotions = [item['emotion'] for item in self.data]
        emotion_counts = Counter(emotions)
        
        print("\n📈 Emotion Distribution:")
        for emotion, count in emotion_counts.items():
            emotion_name = {
                'neu': 'Neutral', 'ang': 'Anger', 'sad': 'Sadness', 
                'fru': 'Frustration', 'xxx': 'Unknown'
            }.get(emotion, emotion)
            print(f"  {emotion_name}: {count} samples")
    
    def get_emotion_labels(self) -> List[int]:
        """Get emotion labels for all samples"""
        return [self.emotion_mapping[item['emotion']] for item in self.data]
    
    def get_texts(self) -> List[str]:
        """Get all text utterances"""
        return [item['text'] for item in self.data]
    
    def get_audio_paths(self) -> List[str]:
        """Get audio file paths (if they exist)"""
        audio_paths = []
        for item in self.data:
            audio_path = os.path.join(self.root_dir, item['audio_path'])
            audio_paths.append(audio_path if os.path.exists(audio_path) else None)
        return audio_paths
    
    def __len__(self):
        return len(self.data)

# === STEP 3: Enhanced ImageBind Classes (from previous script) ===
class MultiHeadSelfAttention(nn.Module):
    """Self-attention mechanism for feature enhancement"""
    
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        
        # Reshape for multi-head attention
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, embed_dim
        )
        
        # Apply output projection and residual connection
        output = self.out_proj(attn_output)
        return self.layer_norm(x + output)

class CrossModalFusion(nn.Module):
    """Cross-modal fusion mechanism"""
    
    def __init__(self, input_dims: Dict[str, int], output_dim: int, fusion_type: str = "attention"):
        super().__init__()
        self.fusion_type = fusion_type
        self.modalities = list(input_dims.keys())
        self.output_dim = output_dim
        
        # Convert ModalityType to string for ModuleDict compatibility
        self.projections = nn.ModuleDict({
            str(modality): nn.Linear(dim, output_dim)
            for modality, dim in input_dims.items()
        })
        
        if fusion_type == "attention":
            self.attention_weights = nn.ModuleDict({
                str(modality): nn.Sequential(
                    nn.Linear(output_dim, output_dim // 2),
                    nn.ReLU(),
                    nn.Linear(output_dim // 2, 1)
                )
                for modality in self.modalities
            })
            
            self.fusion_layer = nn.Sequential(
                nn.Linear(output_dim, output_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(output_dim, output_dim)
            )
        else:  # concat
            concat_input_dim = output_dim * len(self.modalities)
            self.fusion_layer = nn.Sequential(
                nn.Linear(concat_input_dim, output_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(output_dim, output_dim)
            )
        
    def forward(self, modality_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Project all modalities to same dimension
        projected_features = {}
        for modality, features in modality_features.items():
            str_modality = str(modality)
            if str_modality in self.projections:
                projected_features[modality] = self.projections[str_modality](features)
        
        if self.fusion_type == "attention":
            return self._attention_fusion(projected_features)
        else:  # concat
            return self._concat_fusion(projected_features)
    
    def _attention_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        attention_scores = []
        feature_list = []
        
        for modality, feat in features.items():
            str_modality = str(modality)
            score = self.attention_weights[str_modality](feat)
            attention_scores.append(score)
            feature_list.append(feat)
        
        # Normalize attention weights
        attention_weights = F.softmax(torch.stack(attention_scores, dim=1), dim=1)
        
        # Weighted combination
        fused_features = sum(
            weight * feat 
            for weight, feat in zip(attention_weights.unbind(dim=1), feature_list)
        )
        
        return self.fusion_layer(fused_features)
    
    def _concat_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Concatenate all modality features
        concatenated = torch.cat(list(features.values()), dim=-1)
        return self.fusion_layer(concatenated)

class EnhancedImageBindClassifier(nn.Module):
    """Enhanced classifier for IEMOCAP emotion recognition"""
    
    def __init__(self, fusion_type: str = "attention", use_self_attention: bool = True, 
                 num_classes: int = 4, embed_dim: int = 1024):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.use_self_attention = use_self_attention
        
        # Only use TEXT modality for now (can extend to audio/vision later)
        self.modalities = [ModalityType.TEXT]
        
        # Self-attention modules for each modality
        if use_self_attention:
            self.self_attention_modules = nn.ModuleDict({
                str(modality): MultiHeadSelfAttention(embed_dim)
                for modality in self.modalities
            })
        
        # Cross-modal fusion (even with single modality, this provides processing)
        modality_dims = {modality: embed_dim for modality in self.modalities}
        self.fusion_module = CrossModalFusion(
            input_dims=modality_dims,
            output_dim=embed_dim,
            fusion_type=fusion_type
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embed_dim // 2, num_classes)
        )
    
    def forward(self, imagebind_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        enhanced_features = {}
        
        # Apply self-attention enhancement
        if self.use_self_attention:
            for modality, features in imagebind_features.items():
                str_modality = str(modality)
                if str_modality in self.self_attention_modules:
                    # Add sequence dimension for self-attention
                    if features.dim() == 2:
                        features = features.unsqueeze(1)  # [batch, 1, embed_dim]
                    
                    enhanced = self.self_attention_modules[str_modality](features)
                    enhanced_features[modality] = enhanced.squeeze(1)  # Remove seq dim
                else:
                    enhanced_features[modality] = features
        else:
            enhanced_features = imagebind_features
        
        # Apply cross-modal fusion
        fused_features = self.fusion_module(enhanced_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'enhanced_features': enhanced_features,
            'original_features': imagebind_features
        }

# === STEP 4: Feature Extraction ===
def extract_imagebind_features(model, texts: List[str], batch_size: int = 8) -> torch.Tensor:
    """Extract ImageBind features from text data"""
    all_features = []
    
    print(f"🔍 Extracting ImageBind features for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        
        # Prepare data for ImageBind
        text_data = {ModalityType.TEXT: data.load_and_transform_text(batch_texts, device)}
        
        # Extract features
        with torch.no_grad():
            embeddings = model(text_data)
            batch_features = embeddings[ModalityType.TEXT]  # [batch_size, 1024]
            all_features.append(batch_features.cpu())
    
    return torch.cat(all_features, dim=0)

# === STEP 5: Baseline Model ===
class BaselineClassifier(nn.Module):
    """Simple baseline classifier using raw ImageBind features"""
    
    def __init__(self, input_dim: int = 1024, num_classes: int = 4):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

print("✅ All classes defined successfully!")

# === STEP 6: Evaluation Functions ===
def evaluate_model(model, features, labels, model_name="Model"):
    """Evaluate model performance"""
    model.eval()
    with torch.no_grad():
        if isinstance(model, EnhancedImageBindClassifier):
            # Enhanced models expect dictionary input
            feature_dict = {ModalityType.TEXT: features}
            outputs = model(feature_dict)
            logits = outputs['logits']
        else:
            # Baseline model expects tensor input
            logits = model(features)
        
        # Get predictions
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        # Calculate metrics
        accuracy = accuracy_score(labels_np, predictions)
        
        # Emotion names for reporting
        emotion_names = ['Neutral', 'Anger', 'Sadness', 'Frustration']
        
        print(f"\n📊 {model_name} Results:")
        print(f"   Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(
            labels_np, predictions, 
            target_names=emotion_names,
            output_dict=True,
            zero_division=0
        )
        
        print(f"   Macro F1: {report['macro avg']['f1-score']:.4f}")
        print(f"   Weighted F1: {report['weighted avg']['f1-score']:.4f}")
        
        return {
            'accuracy': accuracy,
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score'],
            'predictions': predictions,
            'classification_report': report
        }

def simple_train_model(model, train_features, train_labels, num_epochs=50, lr=0.001):
    """Simple training loop for models"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    print(f"🏋️ Training model for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        if isinstance(model, EnhancedImageBindClassifier):
            # Enhanced models expect dictionary input
            feature_dict = {ModalityType.TEXT: train_features}
            outputs = model(feature_dict)
            logits = outputs['logits']
        else:
            # Baseline model expects tensor input
            logits = model(train_features)
        
        loss = criterion(logits, train_labels)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

# === STEP 7: Main Evaluation Pipeline ===
def main_evaluation():
    """Main evaluation pipeline"""
    
    print("\n" + "="*70)
    print("🚀 STARTING IEMOCAP EMOTION RECOGNITION EVALUATION")
    print("="*70)
    
    # Load datasets
    print("\n📂 Loading IEMOCAP datasets...")
    train_dataset = IEMOCAPDataset("iemocap_processed/iemocap_train.json")
    test_dataset = IEMOCAPDataset("iemocap_processed/iemocap_test.json")
    
    # Extract features
    print("\n🔍 Extracting ImageBind features...")
    
    # Training data
    train_texts = train_dataset.get_texts()
    train_labels = torch.tensor(train_dataset.get_emotion_labels()).to(device)
    train_features = extract_imagebind_features(imagebind_base_model, train_texts).to(device)
    
    # Test data
    test_texts = test_dataset.get_texts()
    test_labels = torch.tensor(test_dataset.get_emotion_labels()).to(device)
    test_features = extract_imagebind_features(imagebind_base_model, test_texts).to(device)
    
    print(f"✅ Training features: {train_features.shape}")
    print(f"✅ Test features: {test_features.shape}")
    
    # Create models
    print("\n🏗️ Creating models...")
    num_classes = 4  # neu, ang, sad, fru
    
    models = {
        'baseline': BaselineClassifier(input_dim=1024, num_classes=num_classes).to(device),
        'enhanced_attention': EnhancedImageBindClassifier(
            fusion_type="attention", use_self_attention=True, num_classes=num_classes
        ).to(device),
        'enhanced_concat': EnhancedImageBindClassifier(
            fusion_type="concat", use_self_attention=False, num_classes=num_classes
        ).to(device),
        'self_attention_only': EnhancedImageBindClassifier(
            fusion_type="concat", use_self_attention=True, num_classes=num_classes
        ).to(device)
    }
    
    print(f"✅ Created {len(models)} models for comparison")
    
    # Train and evaluate each model
    print("\n🎯 Training and Evaluating Models...")
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"🔄 Processing: {model_name}")
        print(f"{'='*50}")
        
        # Train model
        simple_train_model(model, train_features, train_labels, num_epochs=30)
        
        # Evaluate on test set
        test_results = evaluate_model(model, test_features, test_labels, model_name)
        results[model_name] = test_results
    
    # Compare results
    print("\n" + "="*70)
    print("📈 FINAL PERFORMANCE COMPARISON")
    print("="*70)
    
    print(f"{'Model':<20} {'Accuracy':<12} {'Macro F1':<12} {'Weighted F1':<12}")
    print("-" * 60)
    
    best_accuracy = 0
    best_model = ""
    baseline_accuracy = results['baseline']['accuracy']
    
    for model_name, metrics in results.items():
        accuracy = metrics['accuracy']
        macro_f1 = metrics['macro_f1']
        weighted_f1 = metrics['weighted_f1']
        
        print(f"{model_name:<20} {accuracy:<12.4f} {macro_f1:<12.4f} {weighted_f1:<12.4f}")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model_name
    
    # Show improvements
    print(f"\n🏆 Best Model: {best_model}")
    print(f"   Accuracy: {best_accuracy:.4f}")
    
    print(f"\n📊 Improvements over Baseline:")
    for model_name, metrics in results.items():
        if model_name != 'baseline':
            improvement = metrics['accuracy'] - baseline_accuracy
            print(f"   {model_name}: {improvement:+.4f}")
            if improvement > 0:
                print(f"      ✅ {improvement:.4f} improvement!")
            else:
                print(f"      ⚠️ No improvement")
    
    return results

# === STEP 8: K-Fold Cross Validation (Optional) ===
def kfold_evaluation(k=5):
    """K-fold cross validation on full dataset"""
    
    print(f"\n🔄 Starting {k}-Fold Cross Validation...")
    
    # Load full dataset (combine train + test)
    train_dataset = IEMOCAPDataset("iemocap_processed/iemocap_train.json")
    test_dataset = IEMOCAPDataset("iemocap_processed/iemocap_test.json")
    
    # Combine datasets
    all_texts = train_dataset.get_texts() + test_dataset.get_texts()
    all_labels = train_dataset.get_emotion_labels() + test_dataset.get_emotion_labels()
    
    print(f"📊 Total samples for {k}-fold CV: {len(all_texts)}")
    
    # Extract features for all data
    all_features = extract_imagebind_features(imagebind_base_model, all_texts)
    all_labels = torch.tensor(all_labels)
    
    # K-fold cross validation
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    
    fold_results = {
        'baseline': [],
        'enhanced_attention': [],
        'enhanced_concat': [],
        'self_attention_only': []
    }
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_features)):
        print(f"\n📁 Fold {fold + 1}/{k}")
        
        # Split data
        train_features = all_features[train_idx].to(device)
        val_features = all_features[val_idx].to(device)
        train_labels = all_labels[train_idx].to(device)
        val_labels = all_labels[val_idx].to(device)
        
        # Create models for this fold
        models = {
            'baseline': BaselineClassifier(input_dim=1024, num_classes=4).to(device),
            'enhanced_attention': EnhancedImageBindClassifier(
                fusion_type="attention", use_self_attention=True, num_classes=4
            ).to(device),
            'enhanced_concat': EnhancedImageBindClassifier(
                fusion_type="concat", use_self_attention=False, num_classes=4
            ).to(device),
            'self_attention_only': EnhancedImageBindClassifier(
                fusion_type="concat", use_self_attention=True, num_classes=4
            ).to(device)
        }
        
        # Train and evaluate each model
        for model_name, model in models.items():
            # Train model
            simple_train_model(model, train_features, train_labels, num_epochs=20)
            
            # Evaluate
            val_results = evaluate_model(model, val_features, val_labels, 
                                       f"{model_name}_fold{fold+1}")
            fold_results[model_name].append(val_results['accuracy'])
    
    # Average results across folds
    print(f"\n📊 {k}-Fold Cross Validation Results:")
    print(f"{'Model':<20} {'Mean Accuracy':<15} {'Std Dev':<10}")
    print("-" * 50)
    
    for model_name, accuracies in fold_results.items():
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print(f"{model_name:<20} {mean_acc:<15.4f} ±{std_acc:<9.4f}")
    
    return fold_results

if __name__ == "__main__":
    # Run main evaluation
    results = main_evaluation()
    
    # Optional: Run K-fold cross validation
    print("\n" + "="*70)
    response = input("🤔 Run K-fold cross validation? (y/n): ").lower().strip()
    if response == 'y' or response == 'yes':
        kfold_results = kfold_evaluation(k=5)
    
    print("\n🎉 Evaluation completed!")
    print("="*70)