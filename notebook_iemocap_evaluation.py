# ============================================================================
# IEMOCAP Emotion Recognition Evaluation for Jupyter Notebook
# Copy these cells into your enhanced_imagebind_demo.ipynb
# ============================================================================

# === CELL 1: Data Loading ===
"""
Run this first to load and prepare IEMOCAP data
"""
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score, classification_report
from imagebind import data
from imagebind.models.imagebind_model import ModalityType

# Set device (use the same device as your existing setup)
device = "cpu"  # Change to "cuda" if you were using GPU

class IEMOCAPDataset:
    """IEMOCAP dataset loader"""
    def __init__(self, json_path: str):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        
        self.emotion_mapping = {'neu': 0, 'ang': 1, 'sad': 2, 'fru': 3}
        # Filter out 'xxx' (unknown) emotions
        self.data = [item for item in self.data if item['emotion'] != 'xxx']
        print(f"📊 Loaded {len(self.data)} valid samples")
        
        # Show distribution
        emotions = [item['emotion'] for item in self.data]
        emotion_counts = Counter(emotions)
        emotion_names = {'neu': 'Neutral', 'ang': 'Anger', 'sad': 'Sadness', 'fru': 'Frustration'}
        print("Emotion Distribution:")
        for emotion, count in emotion_counts.items():
            print(f"  {emotion_names[emotion]}: {count} samples")
    
    def get_texts(self): 
        return [item['text'] for item in self.data]
    
    def get_emotion_labels(self): 
        return [self.emotion_mapping[item['emotion']] for item in self.data]

# Load datasets
print("📂 Loading IEMOCAP datasets...")
train_dataset = IEMOCAPDataset("iemocap_processed/iemocap_train.json")
test_dataset = IEMOCAPDataset("iemocap_processed/iemocap_test.json")

# ============================================================================

# === CELL 2: Enhanced Models (Your existing classes) ===
"""
Use your existing MultiHeadSelfAttention and EnhancedImageBindClassifier classes here
Or copy them from complete_working_enhanced_imagebind.py
"""

# ============================================================================

# === CELL 3: Feature Extraction ===
"""
Extract ImageBind features from IEMOCAP text data
"""

def extract_imagebind_features_batch(model, texts, batch_size=8):
    """Extract ImageBind features efficiently"""
    all_features = []
    print(f"🔍 Extracting features for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        # Use your existing ImageBind model here
        text_data = {ModalityType.TEXT: data.load_and_transform_text(batch_texts, device)}
        
        with torch.no_grad():
            embeddings = model(text_data)  # Use your loaded ImageBind model
            all_features.append(embeddings[ModalityType.TEXT].cpu())
        
        if (i // batch_size + 1) % 2 == 0:
            print(f"   Processed {min(i + batch_size, len(texts))}/{len(texts)} texts")
    
    return torch.cat(all_features, dim=0)

# Extract features (replace 'model' with your loaded ImageBind model variable)
print("🔍 Extracting ImageBind features...")
train_texts = train_dataset.get_texts()
test_texts = test_dataset.get_texts()
train_labels = torch.tensor(train_dataset.get_emotion_labels()).to(device)
test_labels = torch.tensor(test_dataset.get_emotion_labels()).to(device)

# Replace 'your_imagebind_model' with your actual model variable
# train_features = extract_imagebind_features_batch(your_imagebind_model, train_texts).to(device)
# test_features = extract_imagebind_features_batch(your_imagebind_model, test_texts).to(device)

print(f"✅ Training samples: {len(train_texts)}")
print(f"✅ Test samples: {len(test_texts)}")

# ============================================================================

# === CELL 4: Model Training and Evaluation ===
"""
Train and compare baseline vs enhanced models
"""

def train_model(model, features, labels, model_name, num_epochs=30):
    """Train a model"""
    print(f"\n🏋️ Training {model_name}...")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
            # Enhanced model - expects dictionary input
            feature_dict = {ModalityType.TEXT: features}
            outputs = model(feature_dict)
            logits = outputs['logits']
        else:
            # Baseline model - expects tensor input
            logits = model(features)
        
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

def evaluate_model(model, features, labels, model_name):
    """Evaluate model"""
    model.eval()
    with torch.no_grad():
        if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
            # Enhanced model
            feature_dict = {ModalityType.TEXT: features}
            outputs = model(feature_dict)
            logits = outputs['logits']
        else:
            # Baseline model
            logits = model(features)
        
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        labels_np = labels.cpu().numpy()
        accuracy = accuracy_score(labels_np, predictions)
        
        print(f"📊 {model_name} Accuracy: {accuracy:.4f}")
        return accuracy

# ============================================================================

# === CELL 5: Run Complete Evaluation ===
"""
Create models and run comparison
"""

# Create baseline model
baseline_model = nn.Sequential(
    nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 4)  # 4 emotion classes
).to(device)

# Create enhanced models (modify your existing enhanced models for 4 classes)
# enhanced_attention = EnhancedImageBindClassifier(
#     fusion_type="attention", use_self_attention=True, num_classes=4
# ).to(device)

# enhanced_concat = EnhancedImageBindClassifier(
#     fusion_type="concat", use_self_attention=False, num_classes=4  
# ).to(device)

print("\n" + "="*60)
print("🚀 TRAINING AND EVALUATING MODELS")
print("="*60)

# Train baseline
train_model(baseline_model, train_features, train_labels, "Baseline")
baseline_accuracy = evaluate_model(baseline_model, test_features, test_labels, "Baseline")

# Train enhanced models
# train_model(enhanced_attention, train_features, train_labels, "Enhanced Attention")
# attention_accuracy = evaluate_model(enhanced_attention, test_features, test_labels, "Enhanced Attention")

# train_model(enhanced_concat, train_features, train_labels, "Enhanced Concat")
# concat_accuracy = evaluate_model(enhanced_concat, test_features, test_labels, "Enhanced Concat")

# ============================================================================

# === CELL 6: Results Comparison ===
"""
Compare results and show improvements
"""

print("\n" + "="*60)
print("📈 FINAL RESULTS COMPARISON")
print("="*60)

# Replace with your actual results
results = {
    'baseline': baseline_accuracy,
    # 'enhanced_attention': attention_accuracy,
    # 'enhanced_concat': concat_accuracy
}

print(f"{'Model':<20} {'Accuracy':<12} {'Improvement':<12}")
print("-" * 50)

baseline_acc = results['baseline'] 
print(f"{'BASELINE':<20} {baseline_acc:<12.4f} {'---':<12}")

best_improvement = 0
best_model = "baseline"

for model_name, accuracy in results.items():
    if model_name != 'baseline':
        improvement = accuracy - baseline_acc
        print(f"{model_name:<20} {accuracy:<12.4f} {improvement:+.4f}")
        if improvement > best_improvement:
            best_improvement = improvement
            best_model = model_name

print(f"\n🏆 Results:")
print(f"   Best Model: {best_model}")
if best_improvement > 0:
    print(f"   ✅ Best Improvement: +{best_improvement:.4f}")
    print("   🎉 Self-attention/fusion ARE helping!")
else:
    print(f"   ⚠️  Improvement: {best_improvement:.4f}")
    print("   💡 Try different hyperparameters or more training epochs")

print("\n🎯 IEMOCAP Emotion Recognition Evaluation Complete!")

# ============================================================================