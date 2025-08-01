"""
Configuration file for Enhanced ImageBind IEMOCAP Emotion Recognition

Modify these parameters to customize your training and evaluation.
"""

# Dataset Configuration
IEMOCAP_BASE_PATH = "/Users/zwavo/NO_DELETE/IEMOCAP_full_release"
TRAIN_TEST_SPLIT = 0.8  # 80% training, 20% testing
RANDOM_SEED = 42

# Model Configuration
EMBED_DIM = 1024  # ImageBind embedding dimension
NUM_ATTENTION_HEADS = 8  # For self-attention mechanism
DROPOUT_RATE = 0.3

# Training Configuration
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
BATCH_SIZE = 8  # For feature extraction
WEIGHT_DECAY = 1e-5

# Device Configuration
FORCE_CPU = True  # Set to False to use GPU if available
DEVICE = "cpu" if FORCE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")

# Model Variants to Train
MODELS_TO_TRAIN = {
    'baseline': True,
    'enhanced_attention': True,
    'enhanced_concat': True,
    'self_attention_only': False,  # Additional variant with only self-attention
}

# Emotion Mapping
EMOTION_MAPPING = {
    'neu': 0,    # Neutral
    'ang': 1,    # Anger
    'sad': 2,    # Sadness
    'fru': 3,    # Frustration
    'hap': 4,    # Happiness
    'exc': 5,    # Excitement
    'fear': 6,   # Fear
    'sur': 7,    # Surprise
}

# Output Configuration
SAVE_RESULTS = True
RESULTS_FILE = "iemocap_enhanced_imagebind_results.json"
SAVE_MODELS = False  # Set to True to save trained models
MODEL_SAVE_DIR = "saved_models"

# Evaluation Configuration
VERBOSE_TRAINING = True  # Print training progress
PLOT_RESULTS = False     # Generate plots (requires matplotlib)
DETAILED_METRICS = True  # Calculate precision, recall, F1-score

# Advanced Configuration
GRADIENT_ACCUMULATION = 1  # For handling larger effective batch sizes
MAX_TEXT_LENGTH = 512      # Maximum text length for processing
FUSION_STRATEGIES = ["attention", "concat"]  # Which fusion strategies to test

# Debug Configuration
DEBUG_MODE = False         # Enable debug prints
TEST_MODE = False          # Use small subset for quick testing
TEST_SAMPLES = 100         # Number of samples to use in test mode

# Data Filtering
MIN_TEXT_LENGTH = 3        # Minimum text length (words)
FILTER_UNKNOWN_EMOTIONS = True  # Remove 'xxx' emotions
BALANCE_DATASET = False    # Balance emotion classes (experimental)

print(f"📋 Configuration loaded:")
print(f"   IEMOCAP Path: {IEMOCAP_BASE_PATH}")
print(f"   Device: {DEVICE}")
print(f"   Training epochs: {NUM_EPOCHS}")
print(f"   Models to train: {[k for k, v in MODELS_TO_TRAIN.items() if v]}")