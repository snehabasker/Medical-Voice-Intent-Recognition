"""
Medical Voice Command Intent Recognition System
Author: Sneha Basker
Date: January 2026

Speech-to-intent pipeline for medical voice commands.
Direct application: Radiology transcription systems like Gleamer Voice.

Pipeline:
Speech Input → Whisper (Speech-to-Text) → BERT (Intent Classification) 
→ Entity Extraction → Structured Report Output
"""

import whisper
import torch
from transformers import pipeline
import json
import re
from datetime import datetime
from gtts import gTTS
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

# Medical command intent categories
MEDICAL_INTENTS = [
    "ADD_FINDING",       # "Add finding pneumonia"
    "ADD_DIAGNOSIS",     # "Diagnosis is bronchitis"
    "ADD_MEASUREMENT",   # "Nodule measures 2cm"
    "ADD_RECOMMENDATION", # "Recommend CT scan"
    "FINALIZE_REPORT"    # "Complete report"
]

# Medical terminology database (simplified)
MEDICAL_FINDINGS = [
    "pneumonia", "fracture", "nodule", "mass", "effusion",
    "consolidation", "atelectasis", "cardiomegaly", 
    "infiltrate", "opacity", "lesion"
]

BODY_LOCATIONS = [
    "right upper lobe", "left upper lobe", "right lower lobe",
    "left lower lobe", "right middle lobe", "apex", "base",
    "mediastinum", "hilum", "pleura"
]

# Demo medical commands
DEMO_COMMANDS = [
    "Add finding pneumonia in right upper lobe",
    "Diagnosis is acute bronchitis",
    "Nodule measures 2 centimeters",
    "Recommend follow-up CT scan in 3 months",
    "Finalize report"
]

# ============================================================================
# LOAD MODELS
# ============================================================================

print("="*60)
print("LOADING MODELS")
print("="*60)

# Load Whisper model for speech-to-text
print("\n[1/2] Loading Whisper model...")
whisper_model = whisper.load_model("base")  # Options: tiny, base, small, medium, large
print("✓ Whisper loaded (base model)")

# Load zero-shot classifier for intent recognition
print("\n[2/2] Loading BERT classifier...")
intent_classifier = pipeline(
    "zero-shot-classification", 
    model="facebook/bart-large-mnli"
)
print("✓ BERT classifier loaded")

print("\n" + "="*60)
print(f"Models loaded successfully!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print("="*60)

# ============================================================================
# PIPELINE FUNCTIONS
# ============================================================================

def speech_to_text(audio_file_path):
    """
    Convert speech audio to text using Whisper.
    Uses librosa to load audio (no FFmpeg required).
    
    Args:
        audio_file_path: Path to audio file (mp3, wav, etc.)
        
    Returns:
        text: Transcribed text
    """
    import librosa
    
    # Load audio with librosa at 16kHz (Whisper's sample rate)
    # This works without FFmpeg!
    audio, sr = librosa.load(audio_file_path, sr=16000)
    
    # Transcribe the audio array directly
    result = whisper_model.transcribe(audio)
    return result["text"].strip()


def classify_intent(text):
    """
    Classify medical command intent using zero-shot BERT.
    
    Args:
        text: Transcribed medical command
        
    Returns:
        intent: Predicted intent category
        confidence: Confidence score (0-1)
    """
    result = intent_classifier(text, MEDICAL_INTENTS)
    intent = result['labels'][0]
    confidence = result['scores'][0]
    return intent, confidence


def extract_medical_entities(text, intent):
    """
    Extract medical entities from transcribed text.
    
    Args:
        text: Transcribed command
        intent: Classified intent
        
    Returns:
        entities: Dictionary of extracted entities
    """
    entities = {}
    text_lower = text.lower()
    
    # Extract medical findings
    if intent == "ADD_FINDING":
        for finding in MEDICAL_FINDINGS:
            if finding in text_lower:
                entities['finding'] = finding
                break
        
        # Extract body location
        for location in BODY_LOCATIONS:
            if location in text_lower:
                entities['location'] = location
                break
    
    # Extract measurements
    elif intent == "ADD_MEASUREMENT":
        # Pattern: number + unit (cm, mm, inches)
        measurement_pattern = r'(\d+\.?\d*)\s*(cm|mm|centimeter|millimeter|inch)'
        match = re.search(measurement_pattern, text_lower)
        if match:
            entities['size'] = match.group(1)
            entities['unit'] = match.group(2)
        
        # Extract what is being measured
        for finding in MEDICAL_FINDINGS:
            if finding in text_lower:
                entities['object'] = finding
                break
    
    # Extract diagnosis
    elif intent == "ADD_DIAGNOSIS":
        # Simple diagnosis extraction
        for finding in MEDICAL_FINDINGS:
            if finding in text_lower:
                entities['diagnosis'] = finding
                break
    
    # Extract recommendation
    elif intent == "ADD_RECOMMENDATION":
        recommendation_pattern = r'(ct|mri|x-ray|ultrasound|biopsy|follow-up)'
        match = re.search(recommendation_pattern, text_lower)
        if match:
            entities['procedure'] = match.group(1)
        
        # Extract timeframe
        time_pattern = r'(\d+)\s*(day|week|month|year)'
        match = re.search(time_pattern, text_lower)
        if match:
            entities['timeframe'] = f"{match.group(1)} {match.group(2)}s"
    
    return entities


def generate_report_entry(transcription, intent, confidence, entities):
    """
    Generate structured report entry from processed command.
    
    Args:
        transcription: Original transcribed text
        intent: Classified intent
        confidence: Intent confidence score
        entities: Extracted medical entities
        
    Returns:
        report_entry: Structured JSON output
    """
    report_entry = {
        "timestamp": datetime.now().isoformat(),
        "transcription": transcription,
        "intent": intent,
        "confidence": round(confidence, 3),
        "entities": entities
    }
    
    # Generate human-readable report text
    if intent == "ADD_FINDING" and 'finding' in entities:
        location = entities.get('location', 'unspecified location')
        report_entry['report_text'] = f"{entities['finding'].title()} identified in {location}"
    
    elif intent == "ADD_DIAGNOSIS" and 'diagnosis' in entities:
        report_entry['report_text'] = f"Diagnosis: {entities['diagnosis'].title()}"
    
    elif intent == "ADD_MEASUREMENT" and 'size' in entities:
        obj = entities.get('object', 'structure')
        report_entry['report_text'] = f"{obj.title()} measures {entities['size']}{entities['unit']}"
    
    elif intent == "ADD_RECOMMENDATION" and 'procedure' in entities:
        timeframe = entities.get('timeframe', '')
        report_entry['report_text'] = f"Recommend {entities['procedure'].upper()} {timeframe}"
    
    elif intent == "FINALIZE_REPORT":
        report_entry['report_text'] = "Report finalized"
    
    return report_entry


def process_voice_command(audio_file_path, verbose=True):
    """
    Complete pipeline: Speech → Text → Intent → Entities → Structured Output
    
    Args:
        audio_file_path: Path to audio file
        verbose: Print intermediate steps
        
    Returns:
        report_entry: Complete structured report entry
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Processing: {audio_file_path}")
        print(f"{'='*60}")
    
    # Step 1: Speech-to-Text
    if verbose:
        print("\n[1/4] Speech-to-Text...")
    transcription = speech_to_text(audio_file_path)
    if verbose:
        print(f"Transcribed: \"{transcription}\"")
    
    # Step 2: Intent Classification
    if verbose:
        print("\n[2/4] Intent Classification...")
    intent, confidence = classify_intent(transcription)
    if verbose:
        print(f"Intent: {intent} (confidence: {confidence:.2%})")
    
    # Step 3: Entity Extraction
    if verbose:
        print("\n[3/4] Entity Extraction...")
    entities = extract_medical_entities(transcription, intent)
    if verbose:
        print(f"Entities: {entities}")
    
    # Step 4: Generate Structured Output
    if verbose:
        print("\n[4/4] Generating Structured Output...")
    report_entry = generate_report_entry(transcription, intent, confidence, entities)
    if verbose:
        print(f"Report text: \"{report_entry.get('report_text', 'N/A')}\"")
    
    return report_entry


def generate_complete_report(results):
    """
    Generate a complete radiology report from processed commands.
    
    Args:
        results: List of processed command results
        
    Returns:
        report: Complete structured radiology report
    """
    report = {
        "report_id": "RAD-2026-001",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "findings": [],
        "diagnosis": None,
        "measurements": [],
        "recommendations": [],
        "status": "DRAFT"
    }
    
    for result in results:
        intent = result['intent']
        
        if intent == "ADD_FINDING":
            if 'report_text' in result:
                report['findings'].append(result['report_text'])
        
        elif intent == "ADD_DIAGNOSIS":
            if 'report_text' in result:
                report['diagnosis'] = result['report_text']
        
        elif intent == "ADD_MEASUREMENT":
            if 'report_text' in result:
                report['measurements'].append(result['report_text'])
        
        elif intent == "ADD_RECOMMENDATION":
            if 'report_text' in result:
                report['recommendations'].append(result['report_text'])
        
        elif intent == "FINALIZE_REPORT":
            report['status'] = "FINALIZED"
    
    return report


# ============================================================================
# CREATE DEMO AUDIO FILES
# ============================================================================

def create_demo_audio_files():
    """
    Generate demo audio files using text-to-speech.
    
    Returns:
        audio_files: List of generated audio file paths
    """
    # Create audio directory
    audio_dir = "demo_audio"
    os.makedirs(audio_dir, exist_ok=True)
    
    # Generate audio files
    audio_files = []
    print("\n" + "="*60)
    print("GENERATING DEMO AUDIO FILES")
    print("="*60 + "\n")
    
    for i, command in enumerate(DEMO_COMMANDS, 1):
        filename = f"{audio_dir}/command_{i}.mp3"
        tts = gTTS(text=command, lang='en', slow=False)
        tts.save(filename)
        audio_files.append(filename)
        print(f"✓ Generated: {filename}")
        print(f"  Text: \"{command}\"\n")
    
    print(f"Created {len(audio_files)} demo audio files")
    return audio_files


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_results(results, ground_truth):
    """
    Evaluate intent classification accuracy.
    
    Args:
        results: List of processed results
        ground_truth: List of expected intent labels
        
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    correct = 0
    total = len(results)
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60 + "\n")
    
    for i, (result, expected) in enumerate(zip(results, ground_truth), 1):
        predicted = result['intent']
        is_correct = predicted == expected
        correct += is_correct
        
        status = "✓" if is_correct else "✗"
        print(f"{status} Command {i}: {predicted} {'==' if is_correct else '!='} {expected}")
    
    accuracy = (correct / total) * 100
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    entities_found = sum(1 for r in results if r['entities'])
    entity_rate = (entities_found / total) * 100
    
    metrics = {
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "entity_extraction_rate": entity_rate,
        "correct": correct,
        "total": total
    }
    
    print(f"\n{'='*60}")
    print(f"Intent Classification Accuracy: {accuracy:.1f}% ({correct}/{total})")
    print(f"Average Confidence: {avg_confidence:.2%}")
    print(f"Entity Extraction Rate: {entity_rate:.1f}% ({entities_found}/{total})")
    print(f"{'='*60}")
    
    return metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main function to run the complete pipeline demonstration.
    """
    print("\n" + "="*60)
    print("MEDICAL VOICE COMMAND INTENT RECOGNITION SYSTEM")
    print("="*60)
    
    # Create demo audio files
    audio_files = create_demo_audio_files()
    
    # Process all commands
    print("\n" + "="*60)
    print("PROCESSING COMMANDS")
    print("="*60)
    
    all_results = []
    for audio_file in audio_files:
        result = process_voice_command(audio_file, verbose=True)
        all_results.append(result)
    
    # Display structured results
    print("\n" + "="*60)
    print("STRUCTURED OUTPUT - ALL COMMANDS")
    print("="*60 + "\n")
    print(json.dumps(all_results, indent=2))
    
    # Evaluate results
    ground_truth = [
        "ADD_FINDING",
        "ADD_DIAGNOSIS",
        "ADD_MEASUREMENT",
        "ADD_RECOMMENDATION",
        "FINALIZE_REPORT"
    ]
    metrics = evaluate_results(all_results, ground_truth)
    
    # Generate complete report
    complete_report = generate_complete_report(all_results)
    print("\n" + "="*60)
    print("GENERATED RADIOLOGY REPORT")
    print("="*60 + "\n")
    print(json.dumps(complete_report, indent=2))
    
    # Summary
    print("\n" + "="*60)
    print("PROJECT SUMMARY")
    print("="*60 + "\n")
    
    print("✅ Built complete speech-to-intent pipeline for medical voice commands")
    print("\nPipeline Components:")
    print("  1. Speech-to-Text: OpenAI Whisper (base model)")
    print("  2. Intent Classification: BERT zero-shot classification")
    print("  3. Entity Extraction: Rule-based medical NER")
    print("  4. Structured Output: JSON report generation")
    
    print("\nResults:")
    print(f"  • Commands processed: {metrics['total']}")
    print(f"  • Intent accuracy: {metrics['accuracy']:.1f}%")
    print(f"  • Average confidence: {metrics['avg_confidence']:.1%}")
    print(f"  • Entity extraction rate: {metrics['entity_extraction_rate']:.1f}%")
    
    print("\nDirect Applicability to Gleamer Voice:")
    print("  ✓ Speech-to-text processing")
    print("  ✓ Medical intent recognition")
    print("  ✓ Entity extraction from medical terminology")
    print("  ✓ Structured report generation")
    print("  ✓ Real-time command processing")
    
    print("\nTechnologies Demonstrated:")
    print("  • OpenAI Whisper")
    print("  • BERT/Transformers")
    print("  • Medical NLP")
    print("  • Intent Classification")
    print("  • Entity Extraction")
    print("  • Healthcare AI")
    
    print("\n" + "="*60)
    print("PROCESSING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
