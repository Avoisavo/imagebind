#!/usr/bin/env python3
"""
Training and Evaluation Script for Enhanced ImageBind
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import json
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import os
from enhanced_imagebind import EnhancedImageBind, ModelEvaluator, compare_models
from imagebind.models.imagebind_model import ModalityType


class IEMOCAPDataset(Dataset):
    """Dataset class for IEMOCAP data"""
    
    def __init__(self, data_path: str, features_path: str, transform=None):
        """
        Args:
            data_path: Path to processed_iemocap.pkl
            features_path: Path to preprocessed_data directory
        """
        self.transform = transform
        
        # Load processed data
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)
        
        # Load precomputed features
        self.audio_features = np.load(os.path.join(features_path, 'audio_features.npy'))
        self.text_features = np.load(os.path.join(features_path, 'text_features.npy'))
        self.video_features = np.load(os.path.join(features_path, 'video_features.npy'))
        
        # Load metadata
        with open(os.path.join(features_path, 'metadata.json'), 'r') as f:
            self.metadata = json.load(f)
        
        # Prepare emotion labels
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        self.label_encoder = LabelEncoder()
        
        # Extract labels from data
        self.labels = []
        self.valid_indices = []
        
        for i, item in enumerate(self.data):
            if 'emotion' in item and item['emotion'] in self.emotion_labels:
                self.labels.append(item['emotion'])
                self.valid_indices.append(i)
        
        # Encode labels
        self.encoded_labels = self.label_encoder.fit_transform(self.labels)
        
        print(f"Dataset loaded: {len(self.valid_indices)} samples")
        print(f"Features shape - Audio: {self.audio_features.shape}, Text: {self.text_features.shape}, Video: {self.video_features.shape}")
        print(f"Emotion distribution: {dict(zip(*np.unique(self.labels, return_counts=True)))}")
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        
        # Get features
        audio_feat = torch.FloatTensor(self.audio_features[actual_idx])
        text_feat = torch.FloatTensor(self.text_features[actual_idx])
        video_feat = torch.FloatTensor(self.video_features[actual_idx])
        
        # Create input dictionary matching ImageBind format
        inputs = {
            ModalityType.AUDIO: audio_feat,
            ModalityType.TEXT: text_feat,
            ModalityType.VISION: video_feat,
        }
        
        label = torch.LongTensor([self.encoded_labels[idx]])[0]
        
        if self.transform:
            inputs = self.transform(inputs)
        
        return inputs, label


class FeatureProjector(nn.Module):
    """Project features to ImageBind embedding dimension"""
    
    def __init__(self, input_dims: Dict[str, int], output_dim: int = 1024):
        super().__init__()
        self.projectors = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(dim, output_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(output_dim, output_dim)
            )
            for modality, dim in input_dims.items()
        })
    
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs = {}
        for modality, features in inputs.items():
            if modality in self.projectors:
                outputs[modality] = self.projectors[modality](features)
            else:
                outputs[modality] = features
        return outputs


class EnhancedImageBindForIEMOCAP(nn.Module):
    """Enhanced ImageBind adapted for IEMOCAP features"""
    
    def __init__(self, input_dims: Dict[str, int], fusion_type: str = "attention", 
                 use_self_attention: bool = True, num_classes: int = 7):
        super().__init__()
        
        self.embed_dim = 1024
        
        # Project input features to embedding dimension
        self.feature_projector = FeatureProjector(input_dims, self.embed_dim)
        
        # Create enhanced ImageBind (without pretrained weights for custom features)
        self.enhanced_model = EnhancedImageBind(
            pretrained=False,  # Don't use pretrained for custom features
            fusion_type=fusion_type,
            use_self_attention=use_self_attention,
            num_classes=num_classes
        )
    
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Project features to embedding space
        projected_inputs = self.feature_projector(inputs)
        
        # Apply enhanced ImageBind processing
        return self.enhanced_model(projected_inputs)


def create_dataloaders(data_path: str, features_path: str, batch_size: int = 32, 
                      test_size: float = 0.2, random_state: int = 42) -> Tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders"""
    
    # Create dataset
    dataset = IEMOCAPDataset(data_path, features_path)
    
    # Split dataset
    train_size = int((1 - test_size) * len(dataset))
    test_size = len(dataset) - train_size
    
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(random_state)
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    return train_loader, test_loader, dataset


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
               num_epochs: int = 50, learning_rate: float = 1e-4, device: str = 'cpu',
               patience: int = 10) -> Dict[str, List[float]]:
    """Train the model with early stopping"""
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # Move to device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            targets = targets.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs['logits'], targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs['logits'], 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                targets = targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs['logits'], targets)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs['logits'], 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
        
        # Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        
        # Update learning rate
        scheduler.step(val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
        
        print('-' * 60)
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pth'))
    print(f'Training completed. Best validation accuracy: {best_val_acc:.2f}%')
    
    return history


def plot_training_history(history: Dict[str, List[float]], save_path: str = None):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(history['train_loss'], label='Train Loss', color='blue')
    ax1.plot(history['val_loss'], label='Validation Loss', color='red')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracy
    ax2.plot(history['train_acc'], label='Train Accuracy', color='blue')
    ax2.plot(history['val_acc'], label='Validation Accuracy', color='red')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def comprehensive_evaluation(models: Dict[str, nn.Module], test_loader: DataLoader, 
                           device: str = 'cpu') -> Dict[str, Dict[str, float]]:
    """Comprehensive evaluation of multiple models"""
    
    evaluator = ModelEvaluator()
    results = {}
    
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        model_results = evaluator.evaluate_model(model, test_loader, device)
        results[model_name] = model_results
        
        print(f"\n{model_name} Results:")
        print(f"  Accuracy: {model_results['accuracy']:.4f}")
        print(f"  Macro F1: {model_results['macro_f1']:.4f}")
        print(f"  Weighted F1: {model_results['weighted_f1']:.4f}")
        print(f"  Average Loss: {model_results['average_loss']:.4f}")
    
    # Create comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    
    metrics = ['accuracy', 'macro_f1', 'weighted_f1', 'average_loss']
    print(f"{'Model':<20} {'Accuracy':<12} {'Macro F1':<12} {'Weighted F1':<12} {'Avg Loss':<12}")
    print("-" * 80)
    
    for model_name, model_results in results.items():
        print(f"{model_name:<20} {model_results['accuracy']:<12.4f} "
              f"{model_results['macro_f1']:<12.4f} {model_results['weighted_f1']:<12.4f} "
              f"{model_results['average_loss']:<12.4f}")
    
    return results


def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Paths
    data_path = "/Users/zwavo/NO_DELETE/preprocessed_data/processed_iemocap.pkl"
    features_path = "/Users/zwavo/NO_DELETE/preprocessed_data"
    
    # Create dataloaders
    print("Loading data...")
    train_loader, test_loader, dataset = create_dataloaders(
        data_path, features_path, batch_size=32, test_size=0.2
    )
    
    # Define input dimensions based on your preprocessed features
    input_dims = {
        ModalityType.AUDIO: dataset.audio_features.shape[1],  # 88
        ModalityType.TEXT: dataset.text_features.shape[1],    # 100  
        ModalityType.VISION: dataset.video_features.shape[1], # 512
    }
    
    print(f"Input dimensions: {input_dims}")
    
    # Create different model variants
    models = {
        'attention_fusion': EnhancedImageBindForIEMOCAP(
            input_dims, fusion_type="attention", use_self_attention=True
        ),
        'gated_fusion': EnhancedImageBindForIEMOCAP(
            input_dims, fusion_type="gated", use_self_attention=True
        ),
        'concat_fusion': EnhancedImageBindForIEMOCAP(
            input_dims, fusion_type="concat", use_self_attention=True
        ),
        'baseline': EnhancedImageBindForIEMOCAP(
            input_dims, fusion_type="concat", use_self_attention=False
        ),
    }
    
    # Train each model
    histories = {}
    trained_models = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"{'='*60}")
        
        # Train model
        history = train_model(
            model, train_loader, test_loader,
            num_epochs=30, learning_rate=1e-4, device=device, patience=10
        )
        
        histories[model_name] = history
        trained_models[model_name] = model
        
        # Plot training history
        plot_training_history(history, f'{model_name}_training_history.png')
        
        # Save model
        torch.save(model.state_dict(), f'{model_name}_model.pth')
        print(f"Model saved as {model_name}_model.pth")
    
    # Comprehensive evaluation
    final_results = comprehensive_evaluation(trained_models, test_loader, device)
    
    # Save results
    with open('evaluation_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print("\n✅ Training and evaluation completed!")
    print("📊 Results saved to evaluation_results.json")
    print("📈 Training plots saved as *_training_history.png")
    print("💾 Models saved as *_model.pth")
    
    return final_results, histories


if __name__ == "__main__":
    results, histories = main()