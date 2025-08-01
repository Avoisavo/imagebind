import os
import re
import json
from sklearn.model_selection import train_test_split

# ✅ Base directory
base_dir = "IEMOCAP_full_release"

def load_transcripts(path):
    """Load transcripts from a file and return a dictionary of utterance data"""
    transcript_dict = {}
    try:
        with open(path, "r") as f:
            for line in f:
                match = re.match(r"(.+?) \[(\d+\.\d+)-(\d+\.\d+)\]: (.+)", line.strip())
                if match:
                    utt_id, start, end, text = match.groups()
                    transcript_dict[utt_id] = {
                        "start_time": float(start),
                        "end_time": float(end),
                        "text": text
                    }
    except Exception as e:
        print(f"    ❌ Error loading transcripts from {path}: {e}")
    return transcript_dict

def load_emotions(path):
    """Load emotion annotations from a file and return a dictionary"""
    emotion_dict = {}
    try:
        with open(path, "r") as f:
            for line in f:
                # Match the emotion line format: [start - end] utterance_id emotion [values]
                match = re.match(r"\[(\d+\.\d+) - (\d+\.\d+)\]\s+(\S+)\s+(\S+)", line.strip())
                if match:
                    start, end, utt_id, emotion = match.groups()
                    emotion_dict[utt_id] = emotion
    except Exception as e:
        print(f"    ❌ Error loading emotions from {path}: {e}")
    return emotion_dict

def build_dataset(wav_dir, transcript_dict, emotion_dict, session_name, session_num):
    """Build dataset entries for a given session"""
    dataset = []
    session_wav_dir = os.path.join(wav_dir, session_name)
    
    for utt_id in transcript_dict:
        if utt_id not in emotion_dict:
            continue
        
        # Construct the audio file path
        audio_path = os.path.join(session_wav_dir, utt_id + ".wav")
        if not os.path.exists(audio_path):
            continue
        
        # Construct the video file path (videos are available for Session1 only)
        video_path = None
        if session_num == 1:
            video_file = f"{session_name}.avi"
            video_path = os.path.join(base_dir, f"Session{session_num}", "dialog", "avi_S1", "DivX_S1", video_file)
            if not os.path.exists(video_path):
                video_path = None  # Set to None if video file doesn't exist
            
        entry = {
            "utterance_id": utt_id,
            "session": f"Session{session_num}",
            "dialog": session_name,
            "text": transcript_dict[utt_id]["text"],
            "start_time": transcript_dict[utt_id]["start_time"],
            "end_time": transcript_dict[utt_id]["end_time"],
            "emotion": emotion_dict[utt_id],
            "audio_path": audio_path,
            "video_path": video_path,
        }
        dataset.append(entry)
    return dataset

def get_transcription_dir(session_path, session_num):
    """Get the correct transcription directory name for each session"""
    if session_num == 1:
        return os.path.join(session_path, "dialog/transcriptions_S1")
    else:
        return os.path.join(session_path, "dialog/transcriptions")

def discover_sessions_in_directory(transcription_dir):
    """Discover all available session files in a transcription directory"""
    sessions = []
    if os.path.exists(transcription_dir):
        for filename in os.listdir(transcription_dir):
            if filename.endswith('.txt'):
                session_name = filename[:-4]  # Remove .txt extension
                sessions.append(session_name)
    return sorted(sessions)

def main():
    """Main processing function"""
    all_data = []
    
    # Process session 1 only
    for session_num in range(1, 2):
        session_path = os.path.join(base_dir, f"Session{session_num}")
        
        if not os.path.exists(session_path):
            print(f"❌ Session{session_num} directory not found")
            continue
        
        print(f"\n🔄 Processing Session{session_num}...")
        
        # Get the correct transcription directory
        transcription_dir = get_transcription_dir(session_path, session_num)
        emotion_dir = os.path.join(session_path, "dialog/EmoEvaluation")
        wav_dir = os.path.join(session_path, "sentences/wav")
        
        print(f"  📁 Transcription dir: {transcription_dir}")
        print(f"  📁 Emotion dir: {emotion_dir}")
        print(f"  📁 WAV dir: {wav_dir}")
        
        # Check if directories exist
        if not os.path.exists(transcription_dir):
            print(f"  ❌ Transcription directory not found: {transcription_dir}")
            continue
        if not os.path.exists(emotion_dir):
            print(f"  ❌ Emotion directory not found: {emotion_dir}")
            continue
        if not os.path.exists(wav_dir):
            print(f"  ❌ WAV directory not found: {wav_dir}")
            continue
        
        # Discover all sessions in this Session directory
        sessions = discover_sessions_in_directory(transcription_dir)
        print(f"  📋 Found {len(sessions)} dialog sessions: {sessions[:3]}{'...' if len(sessions) > 3 else ''}")
        
        session_total = 0
        for session_name in sessions:
            transcript_path = os.path.join(transcription_dir, f"{session_name}.txt")
            emotion_path = os.path.join(emotion_dir, f"{session_name}.txt")
            session_wav_dir = os.path.join(wav_dir, session_name)
            
            # Check if all required files/directories exist
            missing = []
            if not os.path.exists(transcript_path):
                missing.append("transcript")
            if not os.path.exists(emotion_path):
                missing.append("emotion")
            if not os.path.exists(session_wav_dir):
                missing.append("wav_dir")
            
            if missing:
                print(f"    ⚠️  Skipping {session_name} — missing: {', '.join(missing)}")
                continue

            print(f"    📁 Processing {session_name}...")

            # Load data
            transcripts = load_transcripts(transcript_path)
            emotions = load_emotions(emotion_path)
            session_data = build_dataset(wav_dir, transcripts, emotions, session_name, session_num)
            
            print(f"      ✅ Collected {len(session_data)} utterances")
            all_data.extend(session_data)
            session_total += len(session_data)
        
        print(f"  ✅ Session{session_num} total: {session_total} utterances")

    print(f"\n📊 Total utterances collected: {len(all_data)}")
    
    if len(all_data) == 0:
        print("❌ No data collected! Please check the file paths and data structure.")
        return
    
    # Check emotion distribution
    emotion_counts = {}
    for item in all_data:
        emotion = item["emotion"]
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    print(f"\n📈 Emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    # Filter out classes with too few samples for stratified splitting
    emotion_counts_for_split = {}
    for item in all_data:
        emotion = item["emotion"]
        emotion_counts_for_split[emotion] = emotion_counts_for_split.get(emotion, 0) + 1
    
    # Remove classes with less than 2 samples (can't be stratified)
    filtered_data = []
    removed_emotions = []
    for item in all_data:
        if emotion_counts_for_split[item["emotion"]] >= 2:
            filtered_data.append(item)
        else:
            if item["emotion"] not in removed_emotions:
                removed_emotions.append(item["emotion"])
    
    if removed_emotions:
        print(f"\n⚠️  Removed {len(removed_emotions)} emotion classes with <2 samples: {removed_emotions}")
        print(f"📊 Filtered dataset: {len(filtered_data)} utterances (removed {len(all_data) - len(filtered_data)})")
    
    # Train-test split
    try:
        train_set, test_set = train_test_split(
            filtered_data,
            test_size=0.2,
            random_state=42,
            stratify=[d["emotion"] for d in filtered_data]
        )
        
        # Save JSON files
        os.makedirs("iemocap_processed", exist_ok=True)
        
        with open("iemocap_processed/iemocap_train.json", "w") as f:
            json.dump(train_set, f, indent=2)
        with open("iemocap_processed/iemocap_test.json", "w") as f:
            json.dump(test_set, f, indent=2)

        print(f"\n✅ Successfully saved:")
        print(f"  🚂 Train set: {len(train_set)} samples")
        print(f"  🧪 Test set: {len(test_set)} samples")
        print(f"  💾 Files saved to: iemocap_processed/")
        
    except Exception as e:
        print(f"❌ Error during train-test split: {e}")

if __name__ == "__main__":
    main()