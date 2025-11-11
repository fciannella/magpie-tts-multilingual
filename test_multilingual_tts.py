import requests
import base64
import json
from pydub import AudioSegment
from io import BytesIO
import asyncio
import os
import uuid

def create_base64_audio_string(input_audio_filepath):
    """
    Converts an audio file to a base64-encoded string.
    """
    # Load the audio file as an AudioSegment
    audio_segment = AudioSegment.from_file(input_audio_filepath, format="wav")

    # Use BytesIO to save the audio data to memory
    audio_stream = BytesIO()
    audio_segment.export(audio_stream, format="wav")
    audio_stream.seek(0)  # Reset stream position to the beginning

    # Encode the binary data as a base64 string
    audio_base64_string = base64.b64encode(audio_stream.read()).decode("utf-8")
    return audio_base64_string


async def triton_client(context_audio_filepath, text, language, context_text="None", temperature=0.80, cfg_scale=1.8, topk=80):
    print(f"Testing MultilingualTTS:")
    print(f"  Audio: {context_audio_filepath}")
    print(f"  Text: {text}")
    print(f"  Language: {language}")
    
    # NVCF API endpoint for MultilingualTTS
    function_id = "e948652e-f375-4a53-80f6-d5ef39eff1ad"
    url = f"https://{function_id}.invocation.api.nvcf.nvidia.com/v2/models/multi_lang_tts/infer"
    
    # Get API key from environment variable
    api_key = os.environ.get("NGC_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NGC_API_KEY or NVIDIA_API_KEY environment variable not set. Set it in your .env file or export it.")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # Prepare the audio file
    if context_audio_filepath and context_audio_filepath != "None":
        context_audio_base64 = create_base64_audio_string(context_audio_filepath)
    else:
        context_audio_base64 = "None"

    # Prepare the request payload for MultilingualTTS
    data = {
        "id": str(uuid.uuid4()),
        "inputs": [
            {
                "name": "context_audio_filepath",
                "shape": [1],
                "datatype": "BYTES",
                "data": [context_audio_base64]
            },
            {
                "name": "text",
                "shape": [1],
                "datatype": "BYTES",
                "data": [text]
            },
            {
                "name": "language",
                "shape": [1],
                "datatype": "BYTES",
                "data": [language]
            },
            {
                "name": "context_text",
                "shape": [1],
                "datatype": "BYTES",
                "data": [context_text]
            },
            {
                "name": "temperature",
                "shape": [1],
                "datatype": "FP32",
                "data": [temperature]
            },
            {
                "name": "cfg_scale",
                "shape": [1],
                "datatype": "FP32",
                "data": [cfg_scale]
            },
            {
                "name": "topk",
                "shape": [1],
                "datatype": "UINT8",
                "data": [int(topk)]
            }
        ],
        "outputs": [
            {
                "name": "OUTPUT0",
                "datatype": "BYTES",
                "shape": [1]
            }
        ]
    }
    
    print(f"\nSending request to: {url}")
    print(f"Request payload: {json.dumps(data, indent=2)[:500]}...")  # Print first 500 chars

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        result = response.json()
        output_data = result['outputs'][0]['data'][0]
        
        # Decode base64 string to binary
        audio_binary = base64.b64decode(output_data)
        
        # Convert binary to AudioSegment
        audio_segment = AudioSegment.from_wav(BytesIO(audio_binary))
        
        # Generate output filename based on input
        if context_audio_filepath and context_audio_filepath != "None":
            # Use the original filename if audio was provided
            base_name = os.path.splitext(os.path.basename(context_audio_filepath))[0]
            output_filename = f"output_{base_name}_{language}.wav"
        else:
            # Use language and timestamp for predefined voices
            timestamp = str(uuid.uuid4())[:8]
            output_filename = f"output_{language}_{timestamp}.wav"
        
        # Export the audio file
        audio_segment.export(output_filename, format="wav")
        print(f"✅ Audio saved to: {output_filename}")
        
        return output_filename

    except requests.exceptions.RequestException as e:
        print(f"Error during inference: {e}")
        raise

async def main():
    """Test MultilingualTTS with different languages"""
    
    # # Test 1: English with audio prompt
    # print("\n" + "="*60)
    # print("TEST 1: English with audio prompt")
    # print("="*60)
    # try:
    #     output_file = await triton_client(
    #         context_audio_filepath="./audio_data/graham_hancock_sample_mono_22050.wav",
    #         text="I am here to test the cloning of this model. I hope it works fine!",
    #         language="english",
    #         context_text=""
    #     )
    #     print(f"✅ SUCCESS: Generated audio file: {output_file}")
    # except Exception as e:
    #     print(f"❌ FAILED: {e}")
    
    # Test 2: Spanish with predefined voice
    print("\n" + "="*60)
    print("TEST 2: Spanish with predefined voice")
    print("="*60)
    try:
        output_file = await triton_client(
            context_audio_filepath="None",
            text="Hola, ¿cómo estás? Esta es una prueba del sistema de síntesis de voz.",
            language="spanish",
            context_text="Rate:normal | Speaker and Emotion: | Language:es Dataset:riva_Speaker_ES_Rubby_Carlos Speaker:0_Female 1 Rubby RegularSpeech CallCenter |"
        )
        print(f"✅ SUCCESS: Generated audio file: {output_file}")
    except Exception as e:
        print(f"❌ FAILED: {e}")
    
    # # Test 3: French with predefined voice
    # print("\n" + "="*60)
    # print("TEST 3: French with predefined voice")
    # print("="*60)
    # try:
    #     output_file = await triton_client(
    #         context_audio_filepath="None",
    #         text="Bonjour! Comment allez-vous aujourd'hui?",
    #         language="french",
    #         context_text="Rate:normal | Speaker and Emotion: | Language:Fr Dataset:riva_Speaker_FR_Virginie_Samy Speaker:1_Male 1 Samy Emotion Happy |"
    #     )
    #     print(f"✅ SUCCESS: Generated audio file: {output_file}")
    # except Exception as e:
    #     print(f"❌ FAILED: {e}")
    
    # Test 4: German with predefined voice
    # print("\n" + "="*60)
    # print("TEST 4: German with predefined voice")
    # print("="*60)
    # try:
    #     output_file = await triton_client(
    #         context_audio_filepath="None",
    #         text="Guten Tag! Wie geht es Ihnen?",
    #         language="german",
    #         context_text="Speaker and Emotion: Language:de Dataset:Riva_de Speaker:0 Emotion:Regular"
    #     )
    #     print(f"✅ SUCCESS: Generated audio file: {output_file}")
    # except Exception as e:
    #     print(f"❌ FAILED: {e}")

if __name__ == '__main__':
    print("\n🎤 NVIDIA MultilingualTTS API Test Suite")
    print("="*60)
    asyncio.run(main())
    print("\n" + "="*60)
    print("Tests complete!")
    print("="*60)
