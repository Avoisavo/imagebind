#!/usr/bin/env python3
"""
Enhanced ImageBind with Self-Attention and Fusion Techniques
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
import math
from imagebind.models.imagebind_model import ImageBindModel, ModalityType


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
    """Cross-modal fusion mechanism for combining different modalities"""
    
    def __init__(self, input_dims: Dict[str, int], output_dim: int, fusion_type: str = "attention"):
        super().__init__()
        self.fusion_type = fusion_type
        self.modalities = list(input_dims.keys())
        
        # Project all modalities to same dimension
        self.projections = nn.ModuleDict({
            modality: nn.Linear(dim, output_dim)
            for modality, dim in input_dims.items()
        })
        
        if fusion_type == "attention":
            self.attention_weights = nn.ModuleDict({
                modality: nn.Sequential(
                    nn.Linear(output_dim, output_dim // 2),
                    nn.ReLU(),
                    nn.Linear(output_dim // 2, 1)
                )
                for modality in self.modalities
            })
        elif fusion_type == "gated":
            self.gates = nn.ModuleDict({
                modality: nn.Sequential(
                    nn.Linear(output_dim * len(self.modalities), output_dim),
                    nn.Sigmoid()
                )
                for modality in self.modalities
            })
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, modality_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Project all modalities to same dimension
        projected_features = {}
        for modality, features in modality_features.items():
            if modality in self.projections:
                projected_features[modality] = self.projections[modality](features)
        
        if self.fusion_type == "attention":
            return self._attention_fusion(projected_features)
        elif self.fusion_type == "gated":
            return self._gated_fusion(projected_features)
        else:  # concat
            return self._concat_fusion(projected_features)
    
    def _attention_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Calculate attention weights for each modality
        attention_scores = []
        feature_list = []
        
        for modality, feat in features.items():
            score = self.attention_weights[modality](feat)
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
    
    def _gated_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Concatenate all features for gate calculation
        all_features = torch.cat(list(features.values()), dim=-1)
        
        # Apply gates to each modality
        gated_features = []
        for modality, feat in features.items():
            gate = self.gates[modality](all_features)
            gated_features.append(gate * feat)
        
        # Sum gated features
        fused_features = sum(gated_features)
        return self.fusion_layer(fused_features)
    
    def _concat_fusion(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Simple concatenation and projection
        concatenated = torch.cat(list(features.values()), dim=-1)
        return self.fusion_layer(concatenated)


class EnhancedImageBind(nn.Module):
    """Enhanced ImageBind with self-attention and fusion techniques"""
    
    def __init__(self, pretrained: bool = True, fusion_type: str = "attention", 
                 use_self_attention: bool = True, num_classes: int = 7):
        super().__init__()
        
        # Load base ImageBind model
        self.base_model = ImageBindModel()
        if pretrained:
            from imagebind.models.imagebind_model import imagebind_huge
            self.base_model = imagebind_huge(pretrained=True)
        
        self.use_self_attention = use_self_attention
        self.fusion_type = fusion_type
        
        # Get embedding dimensions from base model
        self.embed_dim = 1024  # Default for imagebind_huge
        
        # Self-attention modules for each modality
        if use_self_attention:
            self.self_attention_modules = nn.ModuleDict({
                ModalityType.VISION: MultiHeadSelfAttention(self.embed_dim),
                ModalityType.AUDIO: MultiHeadSelfAttention(self.embed_dim),
                ModalityType.TEXT: MultiHeadSelfAttention(self.embed_dim),
            })
        
        # Cross-modal fusion
        modality_dims = {
            ModalityType.VISION: self.embed_dim,
            ModalityType.AUDIO: self.embed_dim,
            ModalityType.TEXT: self.embed_dim,
        }
        
        self.fusion_module = CrossModalFusion(
            input_dims=modality_dims,
            output_dim=self.embed_dim,
            fusion_type=fusion_type
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim // 2, num_classes)
        )
        
        # Freeze base model parameters (optional)
        # for param in self.base_model.parameters():
        #     param.requires_grad = False
    
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Get embeddings from base ImageBind model
        base_outputs = self.base_model(inputs)
        
        # Apply self-attention if enabled
        if self.use_self_attention:
            enhanced_outputs = {}
            for modality, features in base_outputs.items():
                if modality in self.self_attention_modules:
                    # Add sequence dimension for self-attention
                    if features.dim() == 2:
                        features = features.unsqueeze(1)  # [batch, 1, embed_dim]
                    
                    enhanced_features = self.self_attention_modules[modality](features)
                    enhanced_outputs[modality] = enhanced_features.squeeze(1)  # Remove seq dim
                else:
                    enhanced_outputs[modality] = features
        else:
            enhanced_outputs = base_outputs
        
        # Apply cross-modal fusion
        fused_features = self.fusion_module(enhanced_outputs)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'individual_features': enhanced_outputs,
            'base_features': base_outputs
        }


class ModelEvaluator:
    """Evaluation metrics and utilities"""
    
    def __init__(self, num_classes: int = 7):
        self.num_classes = num_classes
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    def calculate_accuracy(self, predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """Calculate classification accuracy"""
        pred_classes = torch.argmax(predictions, dim=1)
        return (pred_classes == targets).float().mean().item()
    
    def calculate_f1_score(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Calculate F1 scores per class and macro average"""
        from sklearn.metrics import f1_score, classification_report
        
        pred_classes = torch.argmax(predictions, dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        # Per-class F1 scores
        f1_scores = f1_score(targets_np, pred_classes, average=None, zero_division=0)
        macro_f1 = f1_score(targets_np, pred_classes, average='macro', zero_division=0)
        weighted_f1 = f1_score(targets_np, pred_classes, average='weighted', zero_division=0)
        
        results = {
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
        }
        
        for i, emotion in enumerate(self.emotion_labels):
            if i < len(f1_scores):
                results[f'f1_{emotion}'] = f1_scores[i]
        
        return results
    
    def evaluate_model(self, model: nn.Module, dataloader, device: str = 'cpu') -> Dict[str, float]:
        """Comprehensive model evaluation"""
        model.eval()
        
        all_predictions = []
        all_targets = []
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch in dataloader:
                # Assuming batch contains inputs and targets
                inputs, targets = batch
                
                # Move to device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                targets = targets.to(device)
                
                # Forward pass
                outputs = model(inputs)
                logits = outputs['logits']
                
                # Calculate loss
                loss = criterion(logits, targets)
                total_loss += loss.item()
                
                # Store predictions and targets
                all_predictions.append(logits.cpu())
                all_targets.append(targets.cpu())
        
        # Concatenate all predictions and targets
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Calculate metrics
        accuracy = self.calculate_accuracy(all_predictions, all_targets)
        f1_metrics = self.calculate_f1_score(all_predictions, all_targets)
        avg_loss = total_loss / len(dataloader)
        
        results = {
            'accuracy': accuracy,
            'average_loss': avg_loss,
            **f1_metrics
        }
        
        return results


def compare_models(baseline_model: nn.Module, enhanced_model: nn.Module, 
                  dataloader, device: str = 'cpu') -> Dict[str, Dict[str, float]]:
    """Compare baseline and enhanced models"""
    evaluator = ModelEvaluator()
    
    print("Evaluating baseline model...")
    baseline_results = evaluator.evaluate_model(baseline_model, dataloader, device)
    
    print("Evaluating enhanced model...")
    enhanced_results = evaluator.evaluate_model(enhanced_model, dataloader, device)
    
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    
    print(f"{'Metric':<20} {'Baseline':<15} {'Enhanced':<15} {'Improvement':<15}")
    print("-" * 65)
    
    for metric in baseline_results:
        baseline_val = baseline_results[metric]
        enhanced_val = enhanced_results[metric]
        improvement = enhanced_val - baseline_val
        
        print(f"{metric:<20} {baseline_val:<15.4f} {enhanced_val:<15.4f} {improvement:<15.4f}")
    
    return {
        'baseline': baseline_results,
        'enhanced': enhanced_results
    }


if __name__ == "__main__":
    # Example usage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create enhanced model with different fusion types
    print("Creating enhanced ImageBind models...")
    
    models = {
        'attention_fusion': EnhancedImageBind(fusion_type="attention", use_self_attention=True),
        'gated_fusion': EnhancedImageBind(fusion_type="gated", use_self_attention=True),
        'concat_fusion': EnhancedImageBind(fusion_type="concat", use_self_attention=True),
        'no_attention': EnhancedImageBind(fusion_type="attention", use_self_attention=False),
    }
    
    # Move models to device
    for name, model in models.items():
        models[name] = model.to(device)
        print(f"✅ {name} model created and moved to {device}")
    
    print("\nModels ready for training and evaluation!")