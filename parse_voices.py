"""
Parse multilingual_voices.txt and organize voices by language
"""
import re
import json

def parse_voices_file(filepath="multilingual_voices.txt"):
    """Parse the voices file and organize by language"""
    voices_by_language = {
        "en": [],
        "es": [],
        "fr": [],
        "de": [],
        "it": [],
        "zh": [],
        "vi": []
    }
    
    # Full context mapping for API calls
    voice_context_mapping = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Extract language
            lang_match = re.search(r'Language:(\w+)', line)
            if not lang_match:
                continue
            
            language = lang_match.group(1).lower()
            
            # Normalize language codes
            if language == "zh":
                language = "zh"  # Mandarin
            elif language not in voices_by_language:
                continue  # Skip unsupported languages
            
            # Extract speaker details (everything after "Speaker:")
            speaker_match = re.search(r'Speaker:([^|]+)', line)
            if not speaker_match:
                continue
            
            speaker_full = speaker_match.group(1).strip()
            
            # Format display name: "SpeakerName - Details"
            # Example: "Emma_Fearful_Medium_Correlated" -> "Emma - Fearful Medium Correlated"
            if '_' in speaker_full:
                parts = speaker_full.split('_', 1)
                speaker_name = parts[0]
                details = parts[1].replace('_', ' ') if len(parts) > 1 else ""
                display_name = f"{speaker_name} - {details}" if details else speaker_name
            else:
                display_name = speaker_full
            
            # Store the full context string for API calls
            full_context = f"| {line.split('| ', 1)[1]}" if '| ' in line else line
            
            voices_by_language[language].append({
                "display_name": display_name,
                "full_context": full_context,
                "speaker_full": speaker_full
            })
            
            voice_context_mapping[display_name] = full_context
    
    # Remove duplicates and sort
    for lang in voices_by_language:
        # Remove duplicates based on display_name
        seen = set()
        unique_voices = []
        for voice in voices_by_language[lang]:
            if voice["display_name"] not in seen:
                seen.add(voice["display_name"])
                unique_voices.append(voice)
        
        # Sort by display name
        unique_voices.sort(key=lambda x: x["display_name"])
        voices_by_language[lang] = unique_voices
    
    return voices_by_language, voice_context_mapping

def generate_gradio_constants(voices_by_language):
    """Generate Python code for Gradio constants"""
    
    # Map language codes to full codes
    lang_code_map = {
        "en": "en-US",
        "es": "es-US",
        "fr": "fr-FR",
        "de": "de-DE",  # Will use English voices
        "it": "it-IT",  # Will use English voices  
        "zh": "zh-CN",
        "vi": "vi-VN"
    }
    
    output = []
    output.append("# Generated from multilingual_voices.txt")
    output.append("# Voice selections organized by language\n")
    output.append("VOICES_BY_LANGUAGE = {")
    
    for lang, full_code in lang_code_map.items():
        voices = voices_by_language.get(lang, [])
        
        # For German and Italian, use English voices
        if lang in ["de", "it"] and not voices:
            voices = voices_by_language.get("en", [])
        
        display_names = [v["display_name"] for v in voices]
        output.append(f'    "{full_code}": {json.dumps(display_names, indent=8)},')
    
    output.append("}\n")
    
    output.append("# Mapping from display name to full context string")
    output.append("VOICE_CONTEXT_MAPPING = {")
    
    for lang, voices in voices_by_language.items():
        for voice in voices:
            output.append(f'    "{voice["display_name"]}": "{voice["full_context"]}",')
    
    output.append("}")
    
    return "\n".join(output)

if __name__ == "__main__":
    voices_by_language, voice_context_mapping = parse_voices_file()
    
    print("\n📊 Voice Statistics:")
    for lang, voices in voices_by_language.items():
        print(f"  {lang.upper()}: {len(voices)} voices")
    
    print("\n📝 Sample voices:")
    for lang in ["en", "es", "fr", "zh", "vi"]:
        if voices_by_language[lang]:
            print(f"\n{lang.upper()}:")
            for voice in voices_by_language[lang][:5]:
                print(f"  - {voice['display_name']}")
    
    # Generate constants file
    constants_code = generate_gradio_constants(voices_by_language)
    with open("voice_constants.py", "w", encoding="utf-8") as f:
        f.write(constants_code)
    
    print("\n✅ Generated voice_constants.py")

