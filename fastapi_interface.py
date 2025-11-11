import os
import io
import uuid
import base64
import logging
import requests
import tempfile
import asyncio
import json
from typing import Optional
from pydub import AudioSegment
from io import BytesIO
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import argparse
from pymongo import MongoClient
import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Import from gradio_interface.py
from gradio_interface import (
    format_display_name, 
    triton_magpie_client, 
    triton_multilingual_client,
    MULTILINGUAL_VOICES,
    MULTILINGUAL_VOICES_MAPPING
)

# Log available voices for debugging
logging.info(f"Available multilingual voices: {MULTILINGUAL_VOICES}")
logging.info(f"Available multilingual mappings: {MULTILINGUAL_VOICES_MAPPING}")

# Create FastAPI app
app = FastAPI(
    title="NVIDIA TTS API",
    description="""API for NVIDIA Text-to-Speech synthesis.
    
    Available models:
    - Magpie: Speaker-adaptive TTS with emotion control
    - Multilingual: Supports multiple languages and speakers
    
    Magpie speakers:
    - Lindy (with emotions: NEUTRAL, HAPPY, CALM, FEARFUL, ANGRY, SAD, DISGUSTED)
    - Rodney (with emotions: NEUTRAL, HAPPY, CALM, FEARFUL, ANGRY, SAD, DISGUSTED)
    
    Multilingual voices:
    - EN-US-Female-1.0
    - EN-US-Male-1.0
    - es-US-Female-1.0
    - es-US-Male-1.0
    - fr-FR-Female-1.0
    - fr-FR-Male-1.0
    
    Supported languages for Multilingual:
    - English (en-US)
    - Spanish (es-US)
    - French (fr-FR)
    """,
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create a directory for temporary files if it doesn't exist
os.makedirs("temp_files", exist_ok=True)

# Define request models
class MagpieSpeakerRequest(BaseModel):
    text: str
    speaker_name: str
    emotion: Optional[str] = None
    temperature: float = 0.6
    cfg_scale: float = 2.5
    topk: int = 80
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Hello, this is a test of the Magpie TTS system.",
                "speaker_name": "Lindy",
                "emotion": "NEUTRAL",
                "temperature": 0.6,
                "cfg_scale": 2.5,
                "topk": 80
            }
        }

class MultilingualSpeakerRequest(BaseModel):
    text: str
    speaker_name: str
    language: str
    temperature: float = 0.8
    cfg_scale: float = 1.8
    topk: int = 80
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Hello, this is a test of the Multilingual TTS system.",
                "speaker_name": "EN-US-Female-1.0",
                "language": "en-US",
                "temperature": 0.8,
                "cfg_scale": 1.8,
                "topk": 80
            }
        }

# Define response models
class TTSResponse(BaseModel):
    audio_url: str
    audio_base64: str
    message: str

# Helper functions
def get_available_speakers():
    """Get list of available speakers from ContextText enum"""
    speakers = {}
    for context in ContextText:
        name = context.name
        # Extract speaker name (e.g., LINDY_CMU_NEUTRAL -> Lindy)
        if "_" in name:
            speaker = name.split("_")[0].capitalize()
            emotion = "_".join(name.split("_")[1:])
            if speaker not in speakers:
                speakers[speaker] = []
            speakers[speaker].append({
                "emotion": emotion,
                "context_key": name,
                "context_value": context.value
            })
    return speakers

def get_context_for_speaker(speaker_name, emotion=None):
    """Get context text for a specific speaker and emotion"""
    speaker_name = speaker_name.upper()
    available_speakers = get_available_speakers()
    
    # Check if speaker exists
    speaker_found = False
    for speaker, emotions in available_speakers.items():
        if speaker.upper() == speaker_name:
            speaker_found = True
            # If emotion is specified, find that specific emotion
            if emotion:
                for emotion_data in emotions:
                    if emotion.upper() in emotion_data["emotion"]:
                        return getattr(ContextText, emotion_data["context_key"]).value
                # If emotion not found, use NEUTRAL if available, otherwise first one
                for emotion_data in emotions:
                    if "NEUTRAL" in emotion_data["emotion"]:
                        return getattr(ContextText, emotion_data["context_key"]).value
                return getattr(ContextText, emotions[0]["context_key"]).value
            else:
                # No emotion specified, use NEUTRAL if available, otherwise first one
                for emotion_data in emotions:
                    if "NEUTRAL" in emotion_data["emotion"]:
                        return getattr(ContextText, emotion_data["context_key"]).value
                return getattr(ContextText, emotions[0]["context_key"]).value
    
    if not speaker_found:
        raise ValueError(f"Speaker '{speaker_name}' not found")

def get_multilingual_speakers_and_languages():
    """Extract speakers and languages from MULTILINGUAL_VOICES"""
    speakers = []
    languages = set()
    
    for voice in MULTILINGUAL_VOICES:
        if voice == "None":
            continue
            
        # Extract speaker name and language
        if " - Speaker and Emotion:" in voice:
            speaker_name = voice.split(" - Speaker and Emotion:")[0]
            context_text = voice.split(" - Speaker and Emotion:")[1].strip()
            
            # Extract language code
            if "Language:" in voice:
                lang_part = voice.split("Language:")[1].split(" ")[0]
                if lang_part == "en":
                    language = "en-US"
                elif lang_part == "es":
                    language = "es-US"
                elif lang_part == "fr":
                    language = "fr-FR"
                else:
                    language = lang_part
                    
                languages.add(language)
                speakers.append({
                    "name": speaker_name,
                    "language": language,
                    "context_text": context_text
                })
    
    logging.info(f"Extracted speakers: {speakers}")
    logging.info(f"Extracted languages: {sorted(list(languages))}")
    
    return {
        "speakers": speakers,
        "languages": sorted(list(languages))
    }

def save_audio_to_tempfile(audio_bytes):
    """Save audio bytes to a temporary file"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="temp_files") as temp_file:
        temp_file.write(audio_bytes)
        return temp_file.name

def get_file_as_base64(file_path):
    """Convert a file to base64 string"""
    with open(file_path, "rb") as file:
        return base64.b64encode(file.read()).decode("utf-8")

def cleanup_temp_file(file_path):
    """Delete temporary file after a delay"""
    try:
        # Wait a bit to ensure file is not in use
        asyncio.sleep(60)
        if os.path.exists(file_path):
            os.remove(file_path)
            logging.info(f"Cleaned up temporary file: {file_path}")
    except Exception as e:
        logging.error(f"Error cleaning up temporary file: {e}")

# Connect to MongoDB for actor voices
try:
    actor_mongo_host = os.environ.get("ACTOR_MONGO_HOST", "localhost")
    actor_mongo_port = int(os.environ.get("ACTOR_MONGO_PORT", "27017"))
    actor_mongo_user = os.environ.get("ACTOR_MONGO_USER", "admin")
    actor_mongo_pass = os.environ.get("ACTOR_MONGO_PASS", "secret")
    
    logging.info(f"Attempting to connect to MongoDB at {actor_mongo_host}:{actor_mongo_port}")
    
    actor_mongo_uri = f"mongodb://{actor_mongo_user}:{actor_mongo_pass}@{actor_mongo_host}:{actor_mongo_port}/"
    
    # Add timeout to prevent hanging on unreachable servers
    mongo_client = MongoClient(
        actor_mongo_uri,
        serverSelectionTimeoutMS=5000,  # 5 second timeout
        connectTimeoutMS=5000
    )
    
    # Test the connection
    mongo_client.server_info()
    
    db = mongo_client["audio_sources_db"]
    actors_collection = db["audio_prompts_a2flow"]
    
    ACTORS_DB_AVAILABLE = True
    logging.info(f"✅ Actor voices MongoDB connection established successfully at {actor_mongo_host}:{actor_mongo_port}")
except Exception as e:
    ACTORS_DB_AVAILABLE = False
    logging.warning(f"⚠️ Actor voices MongoDB connection failed: {str(e)}")
    logging.warning(f"The API will run without actor voice database features")
    mongo_client = None
    db = None
    actors_collection = None

async def fetch_actor_voices():
    """Get list of actors with their available emotions from MongoDB."""
    if not ACTORS_DB_AVAILABLE:
        return {}
    
    try:
        pipeline = [
            {"$match": {"actor_name": {"$exists": True}, "emotion": {"$exists": True}}},
            {"$group": {
                "_id": "$actor_name",
                "emotions": {"$addToSet": "$emotion"}
            }},
            {"$sort": {"_id": 1}}
        ]
        
        result = list(actors_collection.aggregate(pipeline))
        actor_voices = {}
        for item in result:
            actor_name = item["_id"]
            emotions = item["emotions"]
            if actor_name and emotions:
                actor_voices[actor_name] = emotions
        
        logging.info(f"Fetched {len(actor_voices)} actors with their emotions from database")
        return actor_voices
    except Exception as e:
        logging.error(f"Error fetching actor voices: {e}")
        return {}

###############################################################################
# API ENDPOINTS
###############################################################################

@app.get("/")
async def root():
    return {"message": "NVIDIA TTS API is running. See /docs for API documentation."}

@app.get("/models")
async def get_models():
    """Get list of available TTS models"""
    return {
        "models": [
            {
                "id": "magpie",
                "name": "Magpie TTS",
                "description": "Speaker-adaptive TTS with emotion control"
            },
            {
                "id": "multilingual",
                "name": "Multilingual TTS",
                "description": "Supports multiple languages and speakers"
            }
        ]
    }

@app.get("/magpie/speakers")
async def get_magpie_speakers():
    """Get list of available Magpie speakers and their emotions"""
    try:
        speakers = get_available_speakers()
        return JSONResponse(content=speakers)
    except Exception as e:
        logging.error(f"Error getting speakers: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/multilingual/speakers")
async def get_multilingual_speakers():
    """Get list of available multilingual speakers"""
    try:
        multilingual_data = get_multilingual_speakers_and_languages()
        return JSONResponse(content={"speakers": multilingual_data["speakers"]})
    except Exception as e:
        logging.error(f"Error getting multilingual speakers: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/multilingual/languages")
async def get_languages():
    """Get list of available languages for multilingual TTS"""
    try:
        multilingual_data = get_multilingual_speakers_and_languages()
        return JSONResponse(content={"languages": multilingual_data["languages"]})
    except Exception as e:
        logging.error(f"Error getting languages: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/a2tts/actors")
async def get_available_actors():
    """Get list of available actors and their emotions for TTS"""
    actor_voices = await fetch_actor_voices()
    return {"actors": actor_voices}

@app.post("/magpie/synthesize", response_model=TTSResponse)
async def synthesize_with_magpie_speaker(
    request: MagpieSpeakerRequest,
    background_tasks: BackgroundTasks
):
    """
    Synthesize speech using Magpie TTS with a predefined speaker.
    
    Available speakers:
    - Lindy (with emotions: NEUTRAL, HAPPY, CALM, FEARFUL, ANGRY, SAD, DISGUSTED)
    - Rodney (with emotions: NEUTRAL, HAPPY, CALM, FEARFUL, ANGRY, SAD, DISGUSTED)
    
    If no emotion is specified, NEUTRAL will be used if available.
    """
    try:
        if not request.speaker_name:
            raise HTTPException(status_code=400, detail="Speaker name is required")
        
        # Get context for speaker
        try:
            context_text = get_context_for_speaker(request.speaker_name, request.emotion)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        
        # Generate speech
        output_path = await triton_magpie_client(
            context_audio_filepath="None",
            text=request.text,
            context_text=context_text,
            temperature=request.temperature,
            cfg_scale=request.cfg_scale,
            topk=request.topk
        )
        
        # Get base64 of the audio file
        audio_base64 = get_file_as_base64(output_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, output_path)
        
        # Return response
        return {
            "audio_url": f"/audio/{os.path.basename(output_path)}",
            "audio_base64": audio_base64,
            "message": f"Speech synthesized successfully with speaker {request.speaker_name}"
        }
    except Exception as e:
        logging.error(f"Error synthesizing speech: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/magpie/synthesize-with-prompt", response_model=TTSResponse)
async def synthesize_with_magpie_audio_prompt(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    audio_file: UploadFile = File(...),
    temperature: float = Form(0.6),
    cfg_scale: float = Form(2.5),
    topk: int = Form(80)
):
    """
    Synthesize speech using Magpie TTS with an audio prompt.
    
    - The audio file is required and will be used as the voice reference.
    - The text is the content you want to synthesize in the voice from the audio prompt.
    """
    try:
        # Save uploaded audio to temp file
        audio_content = await audio_file.read()
        audio_path = save_audio_to_tempfile(audio_content)
        
        # Generate speech
        output_path = await triton_magpie_client(
            context_audio_filepath=audio_path,
            text=text,
            context_text="",
            temperature=temperature,
            cfg_scale=cfg_scale,
            topk=topk
        )
        
        # Get base64 of the audio file
        audio_base64 = get_file_as_base64(output_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, audio_path)
        background_tasks.add_task(cleanup_temp_file, output_path)
        
        # Return response
        return {
            "audio_url": f"/audio/{os.path.basename(output_path)}",
            "audio_base64": audio_base64,
            "message": "Speech synthesized successfully with audio prompt"
        }
    except Exception as e:
        logging.error(f"Error synthesizing speech: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/multilingual/synthesize", response_model=TTSResponse)
async def synthesize_with_multilingual_speaker(
    request: MultilingualSpeakerRequest,
    background_tasks: BackgroundTasks
):
    """
    Synthesize speech using Multilingual TTS with a specified speaker and language.
    
    Available speakers:
    - EN-US-Female-1.0 (English)
    - EN-US-Male-1.0 (English)
    - es-US-Female-1.0 (Spanish)
    - es-US-Male-1.0 (Spanish)
    - fr-FR-Female-1.0 (French)
    - fr-FR-Male-1.0 (French)
    
    Supported languages:
    - en-US (English)
    - es-US (Spanish)
    - fr-FR (French)
    """
    try:
        if not request.speaker_name:
            raise HTTPException(status_code=400, detail="Speaker name is required")
        
        if not request.language:
            raise HTTPException(status_code=400, detail="Language is required")
        
        # Validate language
        multilingual_data = get_multilingual_speakers_and_languages()
        if request.language not in multilingual_data["languages"]:
            raise HTTPException(status_code=404, detail=f"Language '{request.language}' not supported")
        
        # Find the full voice entry for the speaker
        full_voice_entry = None
        for voice in MULTILINGUAL_VOICES:
            if voice != "None" and voice.startswith(request.speaker_name):
                full_voice_entry = voice
                break
        
        if not full_voice_entry:
            raise HTTPException(status_code=404, detail=f"Speaker '{request.speaker_name}' not found")
        
        # Get the display name for this voice entry
        display_name = format_display_name(full_voice_entry)
        logging.info(f"Display name: {display_name}")
        
        # Get the context text from the mapping
        context_text = full_voice_entry
        if display_name in MULTILINGUAL_VOICES_MAPPING:
            context_text = MULTILINGUAL_VOICES_MAPPING[display_name]
            logging.info(f"Using mapped context text: {context_text}")
        
        # Generate speech
        output_path = await triton_multilingual_client(
            context_audio_filepath="None",
            text=request.text,
            language=request.language,
            context_text=context_text,
            temperature=request.temperature,
            cfg_scale=request.cfg_scale,
            topk=request.topk
        )
        
        # Get base64 of the audio file
        audio_base64 = get_file_as_base64(output_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, output_path)
        
        # Return response
        language_name = {
            "en-US": "English",
            "es-US": "Spanish",
            "fr-FR": "French"
        }.get(request.language, request.language)
        
        return {
            "audio_url": f"/audio/{os.path.basename(output_path)}",
            "audio_base64": audio_base64,
            "message": f"Speech synthesized successfully with speaker {request.speaker_name} in {language_name}"
        }
    except Exception as e:
        logging.error(f"Error synthesizing speech: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/multilingual/synthesize-with-prompt", response_model=TTSResponse)
async def synthesize_with_multilingual_audio_prompt(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    language: str = Form(...),
    audio_file: UploadFile = File(...),
    temperature: float = Form(0.8),
    cfg_scale: float = Form(1.8),
    topk: int = Form(80)
):
    """
    Synthesize speech using Multilingual TTS with an audio prompt and specified language.
    
    - The audio file is required and will be used as the voice reference.
    - The language is required and must be one of the supported languages:
      - en-US (English)
      - es-US (Spanish)
      - fr-FR (French)
    """
    try:
        if not language:
            raise HTTPException(status_code=400, detail="Language is required")
        
        # Validate language
        multilingual_data = get_multilingual_speakers_and_languages()
        if language not in multilingual_data["languages"]:
            raise HTTPException(status_code=404, detail=f"Language '{language}' not supported")
        
        # Save uploaded audio to temp file
        audio_content = await audio_file.read()
        audio_path = save_audio_to_tempfile(audio_content)
        
        logging.info(f"Using audio prompt: {audio_path} with language: {language}")
        
        # Generate speech
        output_path = await triton_multilingual_client(
            context_audio_filepath=audio_path,
            text=text,
            language=language,
            context_text="None",
            temperature=temperature,
            cfg_scale=cfg_scale,
            topk=topk
        )
        
        # Get base64 of the audio file
        audio_base64 = get_file_as_base64(output_path)
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_file, audio_path)
        background_tasks.add_task(cleanup_temp_file, output_path)
        
        # Return response
        language_name = {
            "en-US": "English",
            "es-US": "Spanish",
            "fr-FR": "French"
        }.get(language, language)
        
        return {
            "audio_url": f"/audio/{os.path.basename(output_path)}",
            "audio_base64": audio_base64,
            "message": f"Speech synthesized successfully in {language_name} with audio prompt"
        }
    except Exception as e:
        logging.error(f"Error synthesizing speech: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """Get synthesized audio file"""
    file_path = os.path.join("temp_files", filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(file_path, media_type="audio/wav", filename=filename)

# Alias endpoints for convenience
@app.post("/tts/magpie", response_model=TTSResponse)
async def tts_magpie_alias(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    audio_file: UploadFile = File(...),
    temperature: float = Form(0.6),
    cfg_scale: float = Form(2.5),
    topk: int = Form(80)
):
    """Alias for Magpie TTS synthesis with audio prompt"""
    return await synthesize_with_magpie_audio_prompt(
        background_tasks=background_tasks,
        text=text,
        audio_file=audio_file,
        temperature=temperature,
        cfg_scale=cfg_scale,
        topk=topk
    )

@app.post("/tts/multilingual", response_model=TTSResponse)
async def tts_multilingual_alias(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    language: str = Form(...),
    audio_file: UploadFile = File(...),
    temperature: float = Form(0.8),
    cfg_scale: float = Form(1.8),
    topk: int = Form(80)
):
    """Alias for Multilingual TTS synthesis with audio prompt"""
    return await synthesize_with_multilingual_audio_prompt(
        background_tasks=background_tasks,
        text=text,
        language=language,
        audio_file=audio_file,
        temperature=temperature,
        cfg_scale=cfg_scale,
        topk=topk
    )

# Run the server
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NVIDIA TTS FastAPI Interface")
    parser.add_argument("--port", type=int, default=8020, help="Port to run the API on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the API on")
    args = parser.parse_args()
    
    uvicorn.run("fastapi_interface:app", host=args.host, port=args.port, reload=False)

