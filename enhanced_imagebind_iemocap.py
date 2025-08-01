#!/usr/bin/env python3
"""
Enhanced ImageBind for IEMOCAP Emotion Recognition

This is a complete Python script version based on enhanced_imagebind_demo.ipynb
that integrates enhanced ImageBind models with IEMOCAP emotion recognition.

The script includes:
- Fixed Enhanced ImageBind classes from the notebook
- IEMOCAP data parsing for emotion evaluation and transcription files
- Training and evaluation pipelines
- Model comparison and analysis
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ImageBind imports
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

print("📚 Enhanced ImageBind IEMOCAP Script")
print("="*60)
print(f"PyTorch version: {torch.__version__}")
print(f"Device available: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

# Set device
device = "cpu"  # Use CPU as in the original setup
print(f"Using device: {device}")

class IEMOCAPDataParser:
    """Parser for IEMOCAP emotion evaluation and transcription files"""
    
    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.emotion_mapping = {'neu': 0, 'ang': 1, 'sad': 2, 'fru': 3, 'hap': 4, 'exc': 5, 'fear': 6, 'sur': 7}
        self.data = []
        
    def parse_emotion_file(self, file_path: str) -> List[Dict]:
        """Parse a single emotion evaluation file"""
        emotions = []
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Look for emotion annotation lines
            if line.startswith('[') and ']' in line:
                # Parse the emotion line: [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]
                parts = line.split('\t')
                if len(parts) >= 3:
                    time_part = parts[0]
                    turn_name = parts[1]
                    emotion_part = parts[2].split('\t')[0]  # Get just the emotion
                    
                    # Extract emotion (first word after turn name)
                    emotion = emotion_part.strip().split()[0]
                    
                    # Extract time range
                    time_match = re.search(r'\[([\d.]+) - ([\d.]+)\]', time_part)
                    if time_match:
                        start_time = float(time_match.group(1))
                        end_time = float(time_match.group(2))
                        
                        emotions.append({
                            'turn_name': turn_name,
                            'emotion': emotion,
                            'start_time': start_time,
                            'end_time': end_time,
                            'file': os.path.basename(file_path)
                        })
            i += 1
        
        return emotions
    
    def parse_transcription_file(self, file_path: str) -> Dict[str, str]:
        """Parse a transcription file to get text for each turn"""
        transcriptions = {}
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if '[' in line and ']:' in line:
                # Parse: Turn_Name [time_range]: Text
                parts = line.split(']: ', 1)
                if len(parts) == 2:
                    turn_info = parts[0]
                    text = parts[1]
                    
                    # Extract turn name
                    turn_name = turn_info.split(' [')[0]
                    transcriptions[turn_name] = text
        
        return transcriptions
    
    def load_session_data(self, session_path: str) -> List[Dict]:
        """Load all data for a single session"""
        session_path = Path(session_path)
        emotion_dir = session_path / "dialog" / "EmoEvaluation"
        transcription_dir = session_path / "dialog" / "transcriptions_S1"
        
        if not emotion_dir.exists():
            transcription_dir = session_path / "dialog" / "transcriptions"
        
        data = []
        
        # Get all emotion evaluation files
        emotion_files = list(emotion_dir.glob("*.txt"))
        
        for emotion_file in emotion_files:
            if emotion_file.name.startswith('Ses'):
                # Parse emotions
                emotions = self.parse_emotion_file(str(emotion_file))
                
                # Find corresponding transcription file
                base_name = emotion_file.stem
                transcription_file = transcription_dir / f"{base_name}.txt"
                
                if transcription_file.exists():
                    # Parse transcriptions
                    transcriptions = self.parse_transcription_file(str(transcription_file))
                    
                    # Combine emotion and text data
                    for emotion_data in emotions:
                        turn_name = emotion_data['turn_name']
                        if turn_name in transcriptions:
                            combined_data = {
                                **emotion_data,
                                'text': transcriptions[turn_name]
                            }
                            data.append(combined_data)
        
        return data
    
    def load_all_data(self) -> List[Dict]:
        """Load data from all available sessions"""
        all_data = []
        
        # Look for Session directories
        for session_dir in self.base_path.glob("Session*"):
            if session_dir.is_dir():
                print(f"Loading data from {session_dir.name}...")
                session_data = self.load_session_data(str(session_dir))
                all_data.extend(session_data)
                print(f"  Loaded {len(session_data)} samples")
        
        # Filter valid emotions and create final dataset
        valid_data = []
        for item in all_data:
            emotion = item['emotion']
            if emotion in self.emotion_mapping and emotion != 'xxx':
                item['emotion_label'] = self.emotion_mapping[emotion]
                valid_data.append(item)
        
        print(f"\n📊 Total valid samples: {len(valid_data)}")
        
        # Show emotion distribution
        emotions = [item['emotion'] for item in valid_data]
        emotion_counts = Counter(emotions)
        emotion_names = {'neu': 'Neutral', 'ang': 'Anger', 'sad': 'Sadness', 
                        'fru': 'Frustration', 'hap': 'Happiness', 'exc': 'Excitement',
                        'fear': 'Fear', 'sur': 'Surprise'}
        
        print("Emotion Distribution:")
        for emotion, count in emotion_counts.items():
            name = emotion_names.get(emotion, emotion)
            print(f"  {name}: {count} samples")
        
        return valid_data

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

class SingleModalityFusion(nn.Module):
    """Fixed fusion that handles single or multiple modalities"""
    
    def __init__(self, input_dims: Dict[str, int], output_dim: int, fusion_type: str = "attention"):
        super().__init__()
        self.fusion_type = fusion_type
        self.modalities = list(input_dims.keys())
        self.output_dim = output_dim
        
        # Project all modalities to same dimension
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
        else:  # concat - FIXED for variable number of modalities
            # Create fusion layers for different numbers of modalities
            self.fusion_layers = nn.ModuleDict({
                str(i): nn.Sequential(
                    nn.Linear(output_dim * i, output_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(output_dim, output_dim)
                ) for i in range(1, len(self.modalities) + 1)
            })
        
    def forward(self, modality_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Project available modalities to same dimension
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
        if len(features) == 0:
            raise ValueError("No modality features provided")
        
        attention_scores = []
        feature_list = []
        
        for modality, feat in features.items():
            str_modality = str(modality)
            if str_modality in self.attention_weights:
                score = self.attention_weights[str_modality](feat)
                attention_scores.append(score)
                feature_list.append(feat)
        
        if len(attention_scores) == 1:
            # Single modality - no attention needed
            return self.fusion_layer(feature_list[0])
        
        # Multi-modality attention fusion
        attention_weights = F.softmax(torch.stack(attention_scores, dim=1), dim=1)
        fused_features = sum(
            weight * feat 
            for weight, feat in zip(attention_weights.unbind(dim=1), feature_list)
        )
        
        return self.fusion_layer(fused_features)
    
    def _concat_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        if len(features) == 0:
            raise ValueError("No modality features provided")
        
        # Concatenate available features
        concatenated = torch.cat(list(features.values()), dim=-1)
        
        # Use appropriate fusion layer based on number of modalities
        num_modalities = len(features)
        fusion_layer = self.fusion_layers[str(num_modalities)]
        
        return fusion_layer(concatenated)

class FixedEnhancedImageBindClassifier(nn.Module):
    """Fixed Enhanced classifier that works with single or multiple modalities"""
    
    def __init__(self, fusion_type: str = "attention", use_self_attention: bool = True, 
                 num_classes: int = 4, embed_dim: int = 1024):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.use_self_attention = use_self_attention
        
        # Define modalities we'll work with (but model can handle subset)
        self.modalities = [ModalityType.VISION, ModalityType.AUDIO, ModalityType.TEXT]
        
        # Self-attention modules for each modality
        if use_self_attention:
            self.self_attention_modules = nn.ModuleDict({
                str(modality): MultiHeadSelfAttention(embed_dim)
                for modality in self.modalities
            })
        
        # Cross-modal fusion - use the FIXED version
        modality_dims = {modality: embed_dim for modality in self.modalities}
        self.fusion_module = SingleModalityFusion(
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
        
        # Apply self-attention enhancement to available modalities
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
        
        # Apply cross-modal fusion (handles single or multiple modalities)
        fused_features = self.fusion_module(enhanced_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'enhanced_features': enhanced_features,
            'original_features': imagebind_features
        }

class IEMOCAPDataset:
    """IEMOCAP dataset wrapper for the parsed data"""
    
    def __init__(self, data: List[Dict]):
        self.data = data
        
    def get_texts(self) -> List[str]:
        return [item['text'] for item in self.data]
    
    def get_emotion_labels(self) -> List[int]:
        return [item['emotion_label'] for item in self.data]
    
    def get_emotions(self) -> List[str]:
        return [item['emotion'] for item in self.data]

def extract_features_batch(model, texts: List[str], batch_size: int = 8) -> torch.Tensor:
    """Extract ImageBind features from text in batches"""
    all_features = []
    print(f"🔍 Extracting features for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        text_data = {ModalityType.TEXT: data.load_and_transform_text(batch_texts, device)}
        
        with torch.no_grad():
            embeddings = model(text_data)
            all_features.append(embeddings[ModalityType.TEXT].cpu())
    
    return torch.cat(all_features, dim=0)

def train_simple_model(model, features: torch.Tensor, labels: torch.Tensor, 
                      model_name: str, num_epochs: int = 30):
    """Train a simple baseline model"""
    print(f"🏋️ Training {model_name}...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

def train_enhanced_model(model, features: torch.Tensor, labels: torch.Tensor, 
                        model_name: str, num_epochs: int = 30):
    """Train an enhanced model"""
    print(f"🏋️ Training {model_name}...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        feature_dict = {ModalityType.TEXT: features}
        outputs = model(feature_dict)
        loss = criterion(outputs['logits'], labels)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

def evaluate_model(model, features: torch.Tensor, labels: torch.Tensor, 
                  model_name: str, enhanced: bool = False) -> float:
    """Evaluate a model and return accuracy"""
    model.eval()
    with torch.no_grad():
        if enhanced:
            feature_dict = {ModalityType.TEXT: features}
            outputs = model(feature_dict)
            logits = outputs['logits']
        else:
            logits = model(features)
        
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        labels_np = labels.cpu().numpy()
        accuracy = accuracy_score(labels_np, predictions)
        
        print(f"📊 {model_name} Accuracy: {accuracy:.4f}")
        return accuracy

def split_dataset(dataset: IEMOCAPDataset, train_ratio: float = 0.8) -> Tuple[IEMOCAPDataset, IEMOCAPDataset]:
    """Split dataset into train and test sets"""
    total_size = len(dataset.data)
    train_size = int(total_size * train_ratio)
    
    # Shuffle data
    import random
    random.seed(42)
    shuffled_data = dataset.data.copy()
    random.shuffle(shuffled_data)
    
    train_data = shuffled_data[:train_size]
    test_data = shuffled_data[train_size:]
    
    return IEMOCAPDataset(train_data), IEMOCAPDataset(test_data)

def main():
    """Main execution function"""
    print("\n🚀 Starting Enhanced ImageBind IEMOCAP Evaluation")
    print("="*60)
    
    # Step 1: Load ImageBind model
    print("1. 📥 Loading ImageBind model...")
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval().to(device)
    print("✅ ImageBind model loaded.")
    
    # Step 2: Parse IEMOCAP data
    print("\n2. 📂 Parsing IEMOCAP data...")
    parser = IEMOCAPDataParser("/Users/zwavo/NO_DELETE/IEMOCAP_full_release")
    all_data = parser.load_all_data()
    
    if len(all_data) == 0:
        print("❌ No data found! Check the IEMOCAP path.")
        return
    
    # Create dataset and split
    full_dataset = IEMOCAPDataset(all_data)
    train_dataset, test_dataset = split_dataset(full_dataset)
    
    print(f"📊 Dataset split:")
    print(f"   Training samples: {len(train_dataset.data)}")
    print(f"   Test samples: {len(test_dataset.data)}")
    
    # Step 3: Extract features
    print("\n3. 🔍 Extracting ImageBind features...")
    train_texts = train_dataset.get_texts()
    test_texts = test_dataset.get_texts()
    train_labels = torch.tensor(train_dataset.get_emotion_labels()).to(device)
    test_labels = torch.tensor(test_dataset.get_emotion_labels()).to(device)
    
    train_features = extract_features_batch(model, train_texts).to(device)
    test_features = extract_features_batch(model, test_texts).to(device)
    
    print(f"✅ Training features: {train_features.shape}")
    print(f"✅ Test features: {test_features.shape}")
    
    # Determine number of classes
    unique_emotions = set(train_dataset.get_emotions() + test_dataset.get_emotions())
    num_classes = len(unique_emotions)
    print(f"📊 Number of emotion classes: {num_classes}")
    print(f"   Classes: {sorted(unique_emotions)}")
    
    # Step 4: Create models
    print(f"\n4. 🤖 Creating models for {num_classes} classes...")
    
    # Baseline model
    baseline_model = nn.Sequential(
        nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    ).to(device)
    
    # Enhanced models
    enhanced_attention = FixedEnhancedImageBindClassifier(
        fusion_type="attention", use_self_attention=True, num_classes=num_classes
    ).to(device)
    
    enhanced_concat = FixedEnhancedImageBindClassifier(
        fusion_type="concat", use_self_attention=False, num_classes=num_classes
    ).to(device)
    
    print("✅ Models created!")
    
    # Step 5: Train and evaluate
    print("\n5. 🏋️ Training and Evaluating Models...")
    
    # Train baseline
    train_simple_model(baseline_model, train_features, train_labels, "Baseline")
    baseline_accuracy = evaluate_model(baseline_model, test_features, test_labels, "Baseline")
    
    # Train enhanced models
    train_enhanced_model(enhanced_attention, train_features, train_labels, "Enhanced Attention")
    attention_accuracy = evaluate_model(enhanced_attention, test_features, test_labels, "Enhanced Attention", enhanced=True)
    
    train_enhanced_model(enhanced_concat, train_features, train_labels, "Enhanced Concat")
    concat_accuracy = evaluate_model(enhanced_concat, test_features, test_labels, "Enhanced Concat", enhanced=True)
    
    # Step 6: Results comparison
    print("\n" + "="*60)
    print("📈 FINAL RESULTS")
    print("="*60)
    
    results = {
        'baseline': baseline_accuracy,
        'enhanced_attention': attention_accuracy,
        'enhanced_concat': concat_accuracy
    }
    
    print(f"{'Model':<20} {'Accuracy':<12} {'Improvement':<12}")
    print("-" * 50)
    
    baseline_acc = results['baseline']
    print(f"{'BASELINE':<20} {baseline_acc:<12.4f} {'---':<12}")
    
    for model_name, accuracy in results.items():
        if model_name != 'baseline':
            improvement = accuracy - baseline_acc
            print(f"{model_name:<20} {accuracy:<12.4f} {improvement:+.4f}")
    
    print("\n🎯 EVALUATION COMPLETE!")
    
    # Save results
    results_data = {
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
            if name != 'baseline'
        }
    }
    
    with open('iemocap_enhanced_imagebind_results.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print("💾 Results saved to 'iemocap_enhanced_imagebind_results.json'")

if __name__ == "__main__":
    main()