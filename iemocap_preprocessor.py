#!/usr/bin/env python3
"""
IEMOCAP Dataset Preprocessor

This script preprocesses the IEMOCAP dataset for multimodal emotion recognition.
It handles text, audio, and video modalities with the following preprocessing steps:

Text: Tokenization, lowercase conversion, stopword removal, and lemmatization
Audio: openSMILE feature extraction (MFCCs, pitch, loudness, spectral features)
Video: Frame extraction and pixel normalization
Fusion: Concatenation of all modalities into a single feature vector

Author: AI Assistant
Date: 2024
"""

import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

# Text processing
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize

# Audio processing
import librosa
import soundfile as sf
from scipy import signal
from scipy.stats import skew, kurtosis

# Video processing
import cv2
from PIL import Image

# Machine learning
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# Utilities
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IEMOCAPPreprocessor:
    """
    Comprehensive preprocessor for IEMOCAP dataset
    """
    
    def __init__(self, data_path: str, output_path: str = "preprocessed_data"):
        """
        Initialize the preprocessor
        
        Args:
            data_path: Path to IEMOCAP dataset
            output_path: Path to save preprocessed data
        """
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(exist_ok=True)
        
        # Initialize NLTK components
        self._setup_nltk()
        
        # Initialize text processing components
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Initialize scalers
        self.text_scaler = None
        self.audio_scaler = StandardScaler()
        self.video_scaler = MinMaxScaler()
        
        # Feature dimensions
        self.text_features_dim = 100  # TF-IDF features
        self.audio_features_dim = 88   # openSMILE features
        self.video_features_dim = 512  # ResNet features
        
        logger.info("IEMOCAP Preprocessor initialized")
    
    def _setup_nltk(self):
        """Download required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text: lowercase, tokenize, remove stopwords, lemmatize
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token.isalnum() and token not in self.stop_words:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
        
        return ' '.join(processed_tokens)
    
    def extract_text_features(self, text: str) -> np.ndarray:
        """
        Extract TF-IDF features from preprocessed text
        
        Args:
            text: Preprocessed text
            
        Returns:
            TF-IDF feature vector
        """
        if not hasattr(self, 'tfidf_vectorizer'):
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.text_features_dim,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            # Fit on all texts (will be called during preprocessing)
        
        # Transform single text
        features = self.tfidf_vectorizer.transform([text]).toarray()
        return features.flatten()
    
    def extract_opensmile_features(self, audio_path: str) -> np.ndarray:
        """
        Extract openSMILE-like features from audio
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Audio feature vector
        """
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=16000)
            
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfccs_delta = librosa.feature.delta(mfccs)
            mfccs_delta2 = librosa.feature.delta(mfccs, order=2)
            
            # Extract pitch features
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_mean = np.mean(pitches, axis=1)
            pitch_std = np.std(pitches, axis=1)
            
            # Extract spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            
            # Extract loudness (RMS energy)
            rms = librosa.feature.rms(y=y)
            
            # Extract zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)
            
            # Extract spectral contrast
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            
            # Compute statistics for each feature
            features = []
            
            # MFCC statistics
            for mfcc in [mfccs, mfccs_delta, mfccs_delta2]:
                features.extend([
                    np.mean(mfcc, axis=1),
                    np.std(mfcc, axis=1),
                    np.median(mfcc, axis=1),
                    skew(mfcc, axis=1),
                    kurtosis(mfcc, axis=1)
                ])
            
            # Pitch statistics
            features.extend([
                np.mean(pitch_mean),
                np.std(pitch_mean),
                np.median(pitch_mean),
                skew(pitch_mean),
                kurtosis(pitch_mean)
            ])
            
            # Spectral statistics
            for spec_feat in [spectral_centroids, spectral_rolloff, spectral_bandwidth]:
                features.extend([
                    np.mean(spec_feat),
                    np.std(spec_feat),
                    np.median(spec_feat),
                    skew(spec_feat.flatten()),
                    kurtosis(spec_feat.flatten())
                ])
            
            # Energy and ZCR statistics
            for feat in [rms, zcr]:
                features.extend([
                    np.mean(feat),
                    np.std(feat),
                    np.median(feat),
                    skew(feat.flatten()),
                    kurtosis(feat.flatten())
                ])
            
            # Contrast statistics
            features.extend([
                np.mean(contrast),
                np.std(contrast),
                np.median(contrast),
                skew(contrast.flatten()),
                kurtosis(contrast.flatten())
            ])
            
            # Flatten and ensure correct dimension
            feature_vector = np.concatenate([f.flatten() for f in features])
            
            # Pad or truncate to target dimension
            if len(feature_vector) > self.audio_features_dim:
                feature_vector = feature_vector[:self.audio_features_dim]
            elif len(feature_vector) < self.audio_features_dim:
                feature_vector = np.pad(feature_vector, 
                                     (0, self.audio_features_dim - len(feature_vector)),
                                     'constant')
            
            return feature_vector
            
        except Exception as e:
            logger.error(f"Error processing audio {audio_path}: {e}")
            return np.zeros(self.audio_features_dim)
    
    def extract_video_features(self, video_path: str, frame_rate: int = 1) -> np.ndarray:
        """
        Extract video features by sampling frames and computing features
        
        Args:
            video_path: Path to video file
            frame_rate: Number of frames to extract per second
            
        Returns:
            Video feature vector
        """
        try:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Calculate frame indices to extract
            frame_interval = int(fps / frame_rate)
            frame_indices = list(range(0, total_frames, frame_interval))[:30]  # Max 30 frames
            
            features = []
            
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    # Resize frame
                    frame = cv2.resize(frame, (224, 224))
                    
                    # Convert to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Normalize pixel values
                    frame_normalized = frame_rgb.astype(np.float32) / 255.0
                    
                    # Extract simple features (histogram, edge density, etc.)
                    frame_features = self._extract_frame_features(frame_normalized)
                    features.append(frame_features)
            
            cap.release()
            
            if features:
                # Average features across frames
                video_features = np.mean(features, axis=0)
                
                # Ensure correct dimension
                if len(video_features) > self.video_features_dim:
                    video_features = video_features[:self.video_features_dim]
                elif len(video_features) < self.video_features_dim:
                    video_features = np.pad(video_features,
                                         (0, self.video_features_dim - len(video_features)),
                                         'constant')
                
                return video_features
            else:
                return np.zeros(self.video_features_dim)
                
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {e}")
            return np.zeros(self.video_features_dim)
    
    def _extract_frame_features(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract features from a single frame
        
        Args:
            frame: Normalized frame (224x224x3)
            
        Returns:
            Frame feature vector
        """
        features = []
        
        # Color histogram features
        for channel in range(3):
            hist = cv2.calcHist([frame], [channel], None, [32], [0, 1])
            features.extend(hist.flatten())
        
        # Edge density
        gray = np.mean(frame, axis=2)
        edges = cv2.Canny((gray * 255).astype(np.uint8), 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        # Texture features (GLCM-like)
        gray_uint8 = (gray * 255).astype(np.uint8)
        
        # Local binary pattern (simplified)
        lbp = self._compute_lbp(gray_uint8)
        lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 256))
        features.extend(lbp_hist)
        
        # Gradient features
        grad_x = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features.extend([
            np.mean(gradient_magnitude),
            np.std(gradient_magnitude),
            np.median(gradient_magnitude)
        ])
        
        # Additional statistical features
        features.extend([
            np.mean(frame),
            np.std(frame),
            np.median(frame),
            skew(frame.flatten()),
            kurtosis(frame.flatten())
        ])
        
        return np.array(features)
    
    def _compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Compute Local Binary Pattern"""
        lbp = np.zeros_like(image)
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                center = image[i, j]
                code = 0
                for k, (di, dj) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
                    if image[i + di, j + dj] >= center:
                        code |= (1 << k)
                lbp[i, j] = code
        return lbp
    
    def parse_transcription(self, transcription_path: str) -> List[Dict]:
        """
        Parse transcription file and extract utterances with timestamps
        
        Args:
            transcription_path: Path to transcription file
            
        Returns:
            List of utterance dictionaries
        """
        utterances = []
        
        try:
            with open(transcription_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Parse line format: Speaker [start-end]: text
                match = re.match(r'(\S+)\s+\[([\d.]+)-([\d.]+)\]:\s+(.+)', line)
                if match:
                    speaker, start_time, end_time, text = match.groups()
                    utterances.append({
                        'speaker': speaker,
                        'start_time': float(start_time),
                        'end_time': float(end_time),
                        'text': text.strip()
                    })
        
        except Exception as e:
            logger.error(f"Error parsing transcription {transcription_path}: {e}")
        
        return utterances
    
    def preprocess_dataset(self):
        """
        Main preprocessing function for the entire dataset
        """
        logger.info("Starting IEMOCAP dataset preprocessing...")
        
        # Get all session files
        transcription_dir = self.data_path / "transcriptions_S1"
        audio_dir = self.data_path / "wav_S1"
        video_dir = self.data_path / "DivX_S1"
        
        # Get all transcription files
        transcription_files = list(transcription_dir.glob("*.txt"))
        
        # Initialize TF-IDF vectorizer with all texts
        all_texts = []
        for txt_file in transcription_files:
            utterances = self.parse_transcription(txt_file)
            for utterance in utterances:
                processed_text = self.preprocess_text(utterance['text'])
                all_texts.append(processed_text)
        
        # Fit TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.text_features_dim,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.tfidf_vectorizer.fit(all_texts)
        
        # Process each session
        processed_data = []
        
        for txt_file in tqdm(transcription_files, desc="Processing sessions"):
            session_name = txt_file.stem
            
            # Get corresponding audio and video files
            audio_file = audio_dir / f"{session_name}.wav"
            video_file = video_dir / f"{session_name}.avi"
            
            if not audio_file.exists() or not video_file.exists():
                logger.warning(f"Missing audio or video file for session {session_name}")
                continue
            
            # Parse transcriptions
            utterances = self.parse_transcription(txt_file)
            
            # Extract audio features
            audio_features = self.extract_opensmile_features(str(audio_file))
            
            # Extract video features
            video_features = self.extract_video_features(str(video_file))
            
            # Process each utterance
            for utterance in utterances:
                # Preprocess text
                processed_text = self.preprocess_text(utterance['text'])
                text_features = self.extract_text_features(processed_text)
                
                # Create sample
                sample = {
                    'session': session_name,
                    'speaker': utterance['speaker'],
                    'start_time': utterance['start_time'],
                    'end_time': utterance['end_time'],
                    'text': utterance['text'],
                    'processed_text': processed_text,
                    'text_features': text_features.tolist(),
                    'audio_features': audio_features.tolist(),
                    'video_features': video_features.tolist(),
                    'fusion_features': np.concatenate([
                        text_features,
                        audio_features,
                        video_features
                    ]).tolist()
                }
                
                processed_data.append(sample)
        
        # Save processed data
        self._save_processed_data(processed_data)
        
        logger.info(f"Preprocessing completed. Processed {len(processed_data)} samples.")
    
    def _save_processed_data(self, processed_data: List[Dict]):
        """
        Save processed data to files
        
        Args:
            processed_data: List of processed samples
        """
        # Save as JSON
        output_file = self.output_path / "processed_iemocap.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        # Save as pickle for faster loading
        pickle_file = self.output_path / "processed_iemocap.pkl"
        with open(pickle_file, 'wb') as f:
            pickle.dump(processed_data, f)
        
        # Create feature matrices
        text_features = np.array([sample['text_features'] for sample in processed_data])
        audio_features = np.array([sample['audio_features'] for sample in processed_data])
        video_features = np.array([sample['video_features'] for sample in processed_data])
        fusion_features = np.array([sample['fusion_features'] for sample in processed_data])
        
        # Save feature matrices
        np.save(self.output_path / "text_features.npy", text_features)
        np.save(self.output_path / "audio_features.npy", audio_features)
        np.save(self.output_path / "video_features.npy", video_features)
        np.save(self.output_path / "fusion_features.npy", fusion_features)
        
        # Save metadata
        metadata = {
            'num_samples': len(processed_data),
            'text_features_dim': self.text_features_dim,
            'audio_features_dim': self.audio_features_dim,
            'video_features_dim': self.video_features_dim,
            'fusion_features_dim': len(fusion_features[0]),
            'sessions': list(set(sample['session'] for sample in processed_data)),
            'speakers': list(set(sample['speaker'] for sample in processed_data))
        }
        
        with open(self.output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Processed data saved to {self.output_path}")
        logger.info(f"Feature dimensions: Text={self.text_features_dim}, "
                   f"Audio={self.audio_features_dim}, Video={self.video_features_dim}, "
                   f"Fusion={len(fusion_features[0])}")


def main():
    """Main function to run the preprocessor"""
    # Initialize preprocessor
    preprocessor = IEMOCAPPreprocessor(
        data_path="IEMOCAP",
        output_path="preprocessed_data"
    )
    
    # Run preprocessing
    preprocessor.preprocess_dataset()


if __name__ == "__main__":
    main() 