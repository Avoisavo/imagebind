#!/usr/bin/env python3
"""
IEMOCAP Data Analysis Script
Analyzes the emotion distribution and prepares data for ImageBind evaluation
"""

import json
from collections import Counter

print("📊 IEMOCAP Dataset Analysis")
print("="*50)

def load_and_analyze_dataset(json_path, dataset_name):
    """Load and analyze IEMOCAP dataset"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        print(f"\n🔍 {dataset_name} Dataset:")
        print(f"   Total samples: {len(data)}")
        
        # Emotion distribution
        emotions = [item['emotion'] for item in data]
        emotion_counts = Counter(emotions)
        
        print(f"   Emotion distribution:")
        emotion_names = {
            'neu': 'Neutral', 'ang': 'Anger', 'sad': 'Sadness', 
            'fru': 'Frustration', 'xxx': 'Unknown'
        }
        
        valid_emotions = 0
        for emotion, count in emotion_counts.items():
            emotion_name = emotion_names.get(emotion, emotion)
            print(f"     {emotion_name}: {count} samples ({count/len(data)*100:.1f}%)")
            if emotion != 'xxx':
                valid_emotions += count
        
        print(f"   Valid samples (excluding 'xxx'): {valid_emotions}")
        
        # Text length analysis
        text_lengths = [len(item['text'].split()) for item in data]
        print(f"   Average text length: {sum(text_lengths)/len(text_lengths):.1f} words")
        print(f"   Text length range: {min(text_lengths)} - {max(text_lengths)} words")
        
        return data, emotion_counts
        
    except FileNotFoundError:
        print(f"❌ File not found: {json_path}")
        return [], {}
    except Exception as e:
        print(f"❌ Error loading {json_path}: {e}")
        return [], {}

def create_emotion_mapping():
    """Create emotion label mapping for ML"""
    return {
        'neu': 0,  # Neutral
        'ang': 1,  # Anger
        'sad': 2,  # Sadness
        'fru': 3,  # Frustration
        'xxx': 4   # Unknown (to be filtered out)
    }

def prepare_data_for_imagebind(data):
    """Prepare data for ImageBind processing"""
    # Filter out unknown emotions
    valid_data = [item for item in data if item['emotion'] != 'xxx']
    
    emotion_mapping = create_emotion_mapping()
    
    # Extract texts and labels
    texts = [item['text'] for item in valid_data]
    emotion_labels = [emotion_mapping[item['emotion']] for item in valid_data]
    
    return texts, emotion_labels, valid_data

def analyze_text_samples(data, num_samples=5):
    """Show sample texts for each emotion"""
    print(f"\n📝 Sample texts for each emotion:")
    
    emotions_data = {}
    for item in data:
        emotion = item['emotion']
        if emotion not in emotions_data:
            emotions_data[emotion] = []
        emotions_data[emotion].append(item['text'])
    
    emotion_names = {
        'neu': 'Neutral', 'ang': 'Anger', 'sad': 'Sadness', 
        'fru': 'Frustration', 'xxx': 'Unknown'
    }
    
    for emotion, texts in emotions_data.items():
        if emotion != 'xxx':  # Skip unknown
            print(f"\n   {emotion_names[emotion]} ({emotion}):")
            for i, text in enumerate(texts[:num_samples]):
                print(f"     {i+1}. \"{text}\"")

# Main analysis
print("\n🔍 Analyzing IEMOCAP Processed Datasets...")

# Load datasets
train_data, train_emotions = load_and_analyze_dataset(
    "iemocap_processed/iemocap_train.json", "Training"
)
test_data, test_emotions = load_and_analyze_dataset(
    "iemocap_processed/iemocap_test.json", "Test"
)

if train_data and test_data:
    # Combined analysis
    all_data = train_data + test_data
    print(f"\n📊 Combined Dataset:")
    print(f"   Total samples: {len(all_data)}")
    
    # Prepare data for ML
    train_texts, train_labels, train_valid = prepare_data_for_imagebind(train_data)
    test_texts, test_labels, test_valid = prepare_data_for_imagebind(test_data)
    
    print(f"\n🎯 ML-Ready Data:")
    print(f"   Training samples: {len(train_texts)} (valid emotions)")
    print(f"   Test samples: {len(test_texts)} (valid emotions)")
    print(f"   Number of emotion classes: 4 (neu, ang, sad, fru)")
    
    # Show sample texts
    analyze_text_samples(train_data, num_samples=3)
    
    # Data distribution visualization
    try:
        # Create emotion distribution plot
        combined_emotions = Counter()
        combined_emotions.update(train_emotions)
        combined_emotions.update(test_emotions)
        
        # Filter out 'xxx'
        valid_emotions = {k: v for k, v in combined_emotions.items() if k != 'xxx'}
        
        emotion_names = ['Neutral', 'Anger', 'Sadness', 'Frustration']
        emotion_codes = ['neu', 'ang', 'sad', 'fru']
        counts = [valid_emotions.get(code, 0) for code in emotion_codes]
        
        # Simple text-based visualization
        print(f"\n📈 Emotion Distribution Visualization:")
        max_count = max(counts)
        for name, count in zip(emotion_names, counts):
            bar_length = int(40 * count / max_count)
            bar = "█" * bar_length
            print(f"   {name:<12} |{bar:<40} {count:>4}")
        
        print(f"\n✅ Dataset analysis completed!")
        print(f"💡 Ready for ImageBind emotion recognition evaluation")
        
        # Save analysis results
        analysis_results = {
            'train_samples': len(train_texts),
            'test_samples': len(test_texts),
            'emotion_distribution': dict(valid_emotions),
            'emotion_mapping': create_emotion_mapping(),
            'total_valid_samples': len(train_texts) + len(test_texts)
        }
        
        with open('iemocap_analysis_results.json', 'w') as f:
            json.dump(analysis_results, f, indent=2)
        
        print(f"📄 Analysis results saved to: iemocap_analysis_results.json")
        
    except Exception as e:
        print(f"⚠️ Visualization error: {e}")
    
else:
    print("\n❌ Could not load IEMOCAP datasets")
    print("💡 Make sure the following files exist:")
    print("   - iemocap_processed/iemocap_train.json")
    print("   - iemocap_processed/iemocap_test.json")

print("\n" + "="*50)
print("🎯 Next Steps:")
print("1. Use enhanced_imagebind_demo.ipynb for actual ML evaluation")
print("2. Copy the data loading code from this analysis")
print("3. Run ImageBind feature extraction and model comparison")
print("4. Compare baseline vs enhanced models with self-attention/fusion")
print("="*50)