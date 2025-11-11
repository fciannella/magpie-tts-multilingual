import time
import random
import io

import gradio as gr
import numpy as np
import requests
import base64
import tempfile
import os, json
import numpy as np
import pyloudnorm as pyln
import httpx
import asyncio
import aiohttp

import soundfile as sf  # for FLAC to WAV conversion
from scipy.io.wavfile import write
from pydub import AudioSegment
import tempfile
import os
import re
from pymongo import MongoClient
# from langgraph_sdk import get_client  # NOT USED - lg_client defined but never used
from pydub import AudioSegment

from gradio.processing_utils import PUBLIC_HOSTNAME_WHITELIST
from langchain_core.prompts import ChatPromptTemplate  # Modern import from langchain-core
from gradio import themes

# from tme_tts_apps.chain import chain as emotions_chain
# from podcasts.chain_apple import chain as podcasts_chain
# from podcasts.chain_debate import chain as debate_chain
# from podcasts.chain_teatro_cinque import fetch_wikipedia_page
# from podcasts.chain_debate_three import chain as debate_three_chain
# from podcasts.teatro_cinque_agent import build_graph

from import_audio import *
from voice_constants import VOICES_BY_LANGUAGE, VOICE_CONTEXT_MAPPING

import logging
import openai
from openai import OpenAI
from enum import Enum
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any
from enum import Enum
import argparse

# LLM for text generation - using OpenAI via LangChain
from langchain_openai import ChatOpenAI

# Tritonclient not currently used in this interface
# import tritonclient.grpc as grpcclient
# from tritonclient.utils import InferenceServerException
from functools import partial
import uuid
from io import BytesIO

# MultilingualTTS voice options - expanded language support
MULTILINGUAL_VOICES = [
    "None",  # Empty entry that will be sent as "None" string
    # English
    "EN-US-Female-1.0 - Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_WIZWIKI |",
    "EN-US-Male-1.0 - Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_WIZWIKI |",
    # Spanish
    "es-US-Female-1.0 - Speaker and Emotion: Language:es Dataset:Riva_es Speaker:0 Emotion:Regular",
    "es-US-Male-1.0 - Speaker and Emotion: Language:es Dataset:Riva_es Speaker:1 Emotion:Regular",
    # French
    "fr-FR-Female-1.0 - Speaker and Emotion: Language:fr Dataset:Riva_fr Speaker:0 Emotion:Regular",
    "fr-FR-Male-1.0 - Speaker and Emotion: Language:fr Dataset:Riva_fr Speaker:1 Emotion:Regular",
    # German
    "de-DE-Female-1.0 - Speaker and Emotion: Language:de Dataset:Riva_de Speaker:0 Emotion:Regular",
    "de-DE-Male-1.0 - Speaker and Emotion: Language:de Dataset:Riva_de Speaker:1 Emotion:Regular",
    # Italian
    "it-IT-Female-1.0 - Speaker and Emotion: Language:it Dataset:Riva_it Speaker:0 Emotion:Regular",
    "it-IT-Male-1.0 - Speaker and Emotion: Language:it Dataset:Riva_it Speaker:1 Emotion:Regular",
    # Mandarin
    "zh-CN-Female-1.0 - Speaker and Emotion: Language:zh Dataset:Riva_zh Speaker:0 Emotion:Regular",
    "zh-CN-Male-1.0 - Speaker and Emotion: Language:zh Dataset:Riva_zh Speaker:1 Emotion:Regular",
    # Vietnamese
    "vi-VN-Female-1.0 - Speaker and Emotion: Language:vi Dataset:Riva_vi Speaker:0 Emotion:Regular",
    "vi-VN-Male-1.0 - Speaker and Emotion: Language:vi Dataset:Riva_vi Speaker:1 Emotion:Regular"
]

def format_display_name(context_string: str) -> str:
    """Convert full context string to display name"""
    if context_string == "None":
        return context_striwng
    if "Language:" not in context_string:
        return context_string
    
    try:
        # Extract language, dataset and speaker from the string
        lang = context_string.split("Language:")[1].split()[0].upper()
        dataset = context_string.split("Dataset:")[1].split()[0]
        speaker = context_string.split("Speaker:")[1].split()[0]
        
        # Clean up speaker name (remove emotion tags if present)
        speaker = speaker.replace("|", "").strip()
        
        # Format display string
        return f"{lang} - {dataset} - {speaker}"
    except:
        return context_string

# Create mapping for display names to full context strings
MULTILINGUAL_VOICES_MAPPING = {
    "None": "None",  # Map empty entry to "None" string
    **{format_display_name(voice): voice for voice in MULTILINGUAL_VOICES if voice != "None"}
}

# Supported languages for MultilingualTTS
# SUPPORTED_LANGUAGES = {
#     "english": "en-US",
#     "spanish": "es-US",
#     "french": "fr-FR",
#     "german": "de-DE",
#     "italian": "it-IT",
#     "mandarin": "zh-CN",
#     "vietnamese": "vi-VN"
# }

SUPPORTED_LANGUAGES = {
    "english": "english",
    "spanish": "spanish",
    "french": "french",
    "german": "german",
    "italian": "italian",
    "mandarin": "mandarin",
    "vietnamese": "vietnamese"
}

def get_voices_for_language(language):
    """Get available voices for a specific language"""
    # Map language names to codes
    lang_to_code = {
        "english": "en-US",
        "spanish": "es-US",
        "french": "fr-FR",
        "german": "de-DE",
        "italian": "it-IT",
        "mandarin": "zh-CN",
        "vietnamese": "vi-VN"
    }
    
    # Convert language name to code
    lang_code = lang_to_code.get(language.lower(), "en-US")
    
    # Get voices for this language
    voices = VOICES_BY_LANGUAGE.get(lang_code, [])
    
    # Fallback to English voices for German and Italian
    if not voices and lang_code in ["de-DE", "it-IT"]:
        voices = VOICES_BY_LANGUAGE.get("en-US", [])
        logging.info(f"Using English voices for {lang_code}")
    
    logging.info(f"Found {len(voices)} voices for language {language} ({lang_code})")
    return voices

def update_voice_dropdown(language):
    """Update voice dropdown choices based on selected language"""
    voices = get_voices_for_language(language)
    
    logging.info(f"Updating voice dropdown for language: {language}, found {len(voices)} voices")
    
    if voices:
        # Return updated dropdown with new choices and pre-selected first voice
        return gr.update(
            choices=voices,
            value=voices[0],  # Always pre-select first voice
            interactive=True,
            visible=True
        )
    else:
        # No voices found - shouldn't happen but handle gracefully
        logging.warning(f"No voices found for language: {language}")
        return gr.update(
            choices=["No voices available"],
            value="No voices available",
            interactive=False,
            visible=True
        )

def get_voice_context(display_name):
    """Get the full context string for a voice display name"""
    return VOICE_CONTEXT_MAPPING.get(display_name, display_name)



async def process_document(file: Optional[str] = None, url: Optional[str] = None) -> Tuple[str, str]:
    """Process a document using the document processing service."""
    try:
        data = aiohttp.FormData()

        if file:
            data.add_field(
                'file',
                open(file, 'rb'),
                filename=os.path.basename(file),
                content_type='application/octet-stream'
            )
        if url:
            data.add_field('url', url)

        data.add_field('model', 'gpt-3.5-turbo')

        async with aiohttp.ClientSession() as session:
            async with session.post(
                'http://document-processor:8000/docling/process_document', data=data
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return (
                        f"Successfully processed document:\n\n"
                        f"Token count: {result['token_count']}\n"
                        f"Character count: {result['char_count']}\n"
                        f"Source type: {result['source_type']}\n",
                        result['markdown']
                    )
                else:
                    error_text = await response.text()
                    return f"Error: {response.status} - {error_text}", ""
    except Exception as e:
        logging.error(f"Error processing document: {e}")
        return f"Error processing document: {str(e)}", ""




# Magpie ContextText enum - kept for FastAPI Magpie endpoints (not used in Gradio UI)
class ContextText(str, Enum):
    LINDY_MEGATRON = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_MEGATRON |"
    LINDY_KVRET = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_KVRET |"
    LINDY_HARVARD = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_HARVARD |"
    LINDY_AEEC = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_AEEC |"
    LINDY_CMU_HAPPY = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_HAPPY |"
    LINDY_CMU_CALM = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_CALM |"
    LINDY_CMU_FEARFUL = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_FEARFUL |"
    LINDY_DROP = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_DROP |"
    LINDY_TASKMASTER = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_TASKMASTER |"
    LINDY_CMU_NEUTRAL = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_NEUTRAL |"
    LINDY_CMU_ANGRY = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_ANGRY |"
    LINDY_WIZWIKI = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_WIZWIKI |"
    LINDY_CMU_SAD = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_SAD |"
    LINDY_CMU_DISGUSTED = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Lindy_CMU_DISGUSTED |"
    RODNEY_CMU_ANGRY = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_ANGRY |"
    RODNEY_CMU_CALM = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_CALM |"
    RODNEY_AEEC = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_AEEC |"
    RODNEY_CMU_SAD = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_SAD |"
    RODNEY_CMU_FEARFUL = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_FEARFUL |"
    RODNEY_CMU_HAPPY = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_HAPPY |"
    RODNEY_DROP = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_DROP |"
    RODNEY_KVRET = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_KVRET |"
    RODNEY_MEGATRON = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_MEGATRON |"
    RODNEY_CMU_DISGUSTED = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_DISGUSTED |"
    RODNEY_TASKMASTER = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_TASKMASTER |"
    RODNEY_HARVARD = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_HARVARD |"
    RODNEY_WIZWIKI = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_WIZWIKI |"
    RODNEY_CMU_NEUTRAL = "Speaker and Emotion: | Language:en Dataset:Riva Speaker:Rodney_CMU_NEUTRAL |"


PUBLIC_HOSTNAME_WHITELIST.append("127.0.0.1")
PUBLIC_HOSTNAME_WHITELIST.append("libra.nvidia.com")

model_host = os.environ["MODEL_HOST"]
model_port = os.environ["MODEL_PORT"]
# recordings_dir = "/chris_recordings"

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)

# LangGraph client not currently used
# lg_client = get_client(url="http://a2-flow-tts-langgraph-api-1:8000")

# Initialize MongoDB-related variables to None at the start
client = None
db = None
db_audio = None
analytics_db = None
page_views = None
actor_mongo_client = None
actor_db = None
actors_collection = None
MONGODB_AVAILABLE = False

# Get MongoDB connection details from environment variables
mongo_host = os.environ.get("MONGO_HOST", "localhost")
mongo_port = os.environ.get("MONGO_PORT", "27017")
actor_mongo_host = os.environ.get("ACTOR_MONGO_HOST", "localhost")
actor_mongo_port = os.environ.get("ACTOR_MONGO_PORT", "27017")

try:
    # Get MongoDB credentials from environment variables
    mongo_user = os.environ.get("MONGO_INITDB_ROOT_USERNAME", "admin")
    mongo_pass = os.environ.get("MONGO_INITDB_ROOT_PASSWORD", "secret")
    
    # Create MongoDB connection string
    mongo_uri = f"mongodb://{mongo_user}:{mongo_pass}@{mongo_host}:{mongo_port}/"
    
    logging.info(f"Attempting to connect to MongoDB at {mongo_host}:{mongo_port}")
    
    # Connect to MongoDB with timeouts to prevent hanging
    client = MongoClient(
        mongo_uri,
        serverSelectionTimeoutMS=5000,  # 5 second timeout
        connectTimeoutMS=5000
    )
    
    # Test main connection
    client.server_info()
    
    db = client[os.environ.get("A2TTS_MONGO_DB", "audio_sources_db")]
    db_audio = client[os.environ.get("ACTOR_MONGO_DB", "audio_sources_db")]

    # Add new collection for analytics
    analytics_db = client['analytics_db']
    page_views = analytics_db['page_views']

    # Add MongoDB connection for actor voices
    actor_mongo_user = os.environ.get("ACTOR_MONGO_USER", "admin")
    actor_mongo_pass = os.environ.get("ACTOR_MONGO_PASS", "secret")
    
    # Create MongoDB connection string for actor voices
    actor_mongo_uri = f"mongodb://{actor_mongo_user}:{actor_mongo_pass}@{actor_mongo_host}:{actor_mongo_port}/"
    
    logging.info(f"Attempting to connect to actor MongoDB at {actor_mongo_host}:{actor_mongo_port}")
    
    # Connect to MongoDB for actor voices
    actor_mongo_client = MongoClient(
        actor_mongo_uri,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000
    )
    
    # Test actor connection
    actor_mongo_client.server_info()
    
    actor_db = actor_mongo_client[os.environ.get("ACTOR_MONGO_DB", "audio_sources_db")]
    actors_collection = actor_db[os.environ.get("ACTOR_MONGO_COLLECTION", "audio_prompts_a2flow")]

    # Log connection details (without sensitive info)
    logging.info(f"Main MongoDB connected to: {mongo_host}:{mongo_port}")
    logging.info(f"Actor MongoDB connected to: {actor_mongo_host}:{actor_mongo_port}")
    logging.info(f"Using databases: {db.name}, {db_audio.name}")
    logging.info(f"Collections available in db_audio: {db_audio.list_collection_names()}")

    MONGODB_AVAILABLE = True
    logging.info("✅ MongoDB connections established successfully")
except Exception as e:
    MONGODB_AVAILABLE = False
    logging.error(f"⚠️ MongoDB connection failed: {str(e)}")
    logging.error(f"Database features will be disabled, but the interface will still work")
    # Log connection details (without sensitive credentials)
    logging.error(f"Attempted MongoDB host: {mongo_host}:{mongo_port}")
    logging.error(f"Attempted Actor MongoDB host: {actor_mongo_host}:{actor_mongo_port}")
    logging.error(f"Check your .env file and ensure MongoDB is running and accessible")

def preprocess_audio(file_path, output_path="processed_audio.wav"):
    audio = AudioSegment.from_file(file_path)
    audio = audio.set_frame_rate(22050).set_sample_width(2).set_channels(1)  # 16-bit = 2 bytes per sample
    audio.export(output_path, format="wav")
    return output_path


def transcribe_audio(file_path):
    url = "http://riva-stub-service:8000/v1/speech_recognition/transcribe"
    files = {"file": open(file_path, "rb")}
    data = {"language_code": "en-US", "enable_diarization": "false"}

    response = requests.post(url, files=files, data=data)
    response.raise_for_status()
    return response.json()["transcript"]  # Assumes JSON response with transcription


def build_html_table(response_json):
    docs = response_json.get('docs', [])

    html_output = '''
    <style>    
        table {    
            width: 100%;    
            border-collapse: collapse;    
        }    
        th, td {    
            border: 1px solid #ddd;    
            padding: 8px;    
            text-align: left;    
            vertical-align: top;    
        }    
        tr:nth-child(even) {    
            background-color: #f2f2f2;    
        }    
        th {    
            padding-top: 12px;    
            padding-bottom: 12px;    
            background-color: #76b900;    
            color: white;    
        }    
        .audio-column {    
            width: 150px;    
        }    
        .text-column {    
            max-width: 200px;    
            word-wrap: break-word;    
        }    
        audio {    
            width: 100%;    
        }  
    </style>  
    <table>    
        <tr>    
            <th class="audio-column">Audio</th>    
            <th class="text-column">Utterance Text</th>    
            <th class="text-column">Emotion</th>    
        </tr>
    '''

    for doc in docs:
        transcription = doc.get('transcription', '')
        emotion = doc.get('emotion', '')
        audio_base64 = doc.get('audio_base64', '')

        # Construct the data URI for the audio source
        audio_element = 'No audio data available'
        if audio_base64:
            audio_data_uri = f"data:audio/wav;base64,{audio_base64}"
            audio_element = f'<audio controls><source src="{audio_data_uri}" type="audio/wav">Your browser does not support the audio element.</audio>'

        html_output += f'''
        <tr>
            <td>{audio_element}</td>
            <td class="text-column">{transcription}</td>
            <td class="text-column">{emotion}</td>
        </tr>
        '''

    html_output += '</table>'
    return html_output


# def generate_voice_conversion(ref_actor_name, new_actor_name, final_audio_input):
#     file_path = final_audio_input  # Assuming final_audio_input provides the file path
#
#     # Validate inputs
#     if not ref_actor_name:
#         logging.error("The 'ref_actor_name' is required and is missing.")
#         return "Error: 'ref_actor_name' must be provided."
#
#     if not new_actor_name:
#         logging.error("The 'new_actor_name' is required and is missing.")
#         return "Error: 'new_actor_name' must be provided."
#
#
#     if not file_path or not os.path.exists(file_path):
#         logging.error("The 'file_path' is invalid or the file does not exist.")
#         return "Error: A valid file must be provided."
#
#     file_name = os.path.basename(file_path)
#
#     logging.info(f"This is the file path: {file_path}")
#     logging.info(f"This is the new actor name: {new_actor_name}")
#     logging.info(f"This is the reference actor name: {ref_actor_name}")
#     logging.info(f"This is the file name: {file_name}")
#
#     url = "http://voice-conversion:8000/v1/voice-conversion/generate_voice_conversions"
#     headers = {"accept": "application/json"}
#
#     data = {
#         'ref_actor_name': ref_actor_name,
#         'new_actor_name': new_actor_name,
#     }
#
#     with open(file_path, 'rb') as f:
#         files = {
#             'file': (file_name, f, 'audio/wav'),
#         }
#         response = requests.post(url, headers=headers, files=files, data=data)
#
#     if response.status_code == 200:
#         response_json = response.json()
#         html_output = build_html_table(response_json)
#         return html_output
#     else:
#         logging.error(f"Server returned status code {response.status_code} with response: {response.text}")
#         return f"<b>Error:</b> {response.status_code} - {response.text}"


def get_transcript_and_audio(actor_name, emotion):
    collection = db_audio["audio_prompts_a2flow"]

    # Only try to get .value if emotion is not None and has value attribute
    emotion_value = emotion.value if emotion and hasattr(emotion, 'value') else emotion

    logging.info("This is the actor: %s and the emotion: %s", actor_name, emotion_value)
    # Query for the record
    record = collection.find_one({
        "actor_name": actor_name,
        "emotion": emotion_value
    })

    if record:
        logging.info("I found the audio for %s %s", actor_name, emotion_value)
        transcript = record.get("transcription")
        audio_base64 = record.get("audio_base64")
        logging.info("Returning the audio and the transcription, %s %s", transcript, audio_base64[:100])
        return transcript, audio_base64
    else:
        logging.info("I did not find the audio for %s %s", actor_name, emotion_value)
        return None, None


def get_recording_data(actor_name, emotion):
    # Query the database to get transcript and audio_base64 for the actor and emotion
    transcript, audio_base64 = get_transcript_and_audio(actor_name, emotion)
    return transcript, audio_base64


# Helper function to get collection names
def get_collection_names():
    all_collections = db.list_collection_names()
    filtered_collections = [collection for collection in all_collections if collection != "podcasts"]
    return filtered_collections


# Helper function to get document titles from a selected collection
def get_document_titles(collection_name):
    collection = db[collection_name]
    documents = list(collection.find({}, {"title": 1, "_id": 1}))
    return {str(doc["_id"]): doc.get("title") for doc in documents}


# Main function for Gradio to update document titles based on selected collection
def update_documents(collection_name):
    titles = get_document_titles(collection_name)
    if titles:
        return gr.Dropdown.update(choices=titles, value=list(titles.values())[0])
    else:
        return gr.Dropdown.update(choices=[], value=None)


# Store the path of the converted WAV file if needed
converted_wav_paths = {}


def detect_emotions(input_paragraph):
    """
    Sends the sentence to the emotions detection service and returns a list of utterances with emotions.
    """
    logging.info("This is the input paragraph: %s", input_paragraph)
    utterances = emotions_chain.invoke({"speech_content": input_paragraph})
    utterances = json.loads(utterances)
    logging.info("These are the utterances: %s", utterances)
    all_utterances = utterances["utterances"]
    return all_utterances


def get_initial_button_state():
    """Return initial state for feedback buttons (disabled)"""
    return gr.update(interactive=False)


async def triton_multilingual_client(context_audio_filepath, text, language, context_text, temperature=0.80, cfg_scale=1.8, topk=80):
    """Client for Multilingual TTS model"""
    logging.info(f"MultilingualTTS - Audio: {context_audio_filepath}, Language: {language}, Text: {text[:50]}...")
    
    # NVCF API endpoint for MultilingualTTS
    function_id = "e948652e-f375-4a53-80f6-d5ef39eff1ad"
    url = f"https://{function_id}.invocation.api.nvcf.nvidia.com/v2/models/multi_lang_tts/infer"
    
    # Get API key from environment variable
    api_key = os.environ.get("NGC_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NGC_API_KEY or NVIDIA_API_KEY environment variable not set")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # Handle file or context_text case
    if context_audio_filepath and context_audio_filepath != "None":
        try:
            # Load audio with pydub
            audio = AudioSegment.from_file(context_audio_filepath)
            # Convert to WAV format with required parameters
            audio = audio.set_frame_rate(22050).set_channels(1).set_sample_width(2)
            # Export to bytes buffer
            buffer = io.BytesIO()
            audio.export(buffer, format="wav")
            # Convert to base64
            context_audio_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            context_text = "None"  # When using file, context_text should be None
        except Exception as e:
            logging.error(f"Error converting audio to base64: {str(e)}")
            raise
    else:
        context_audio_base64 = "None"
        # Use the full context string from the mapping if available
        if context_text in MULTILINGUAL_VOICES_MAPPING:
            context_text = MULTILINGUAL_VOICES_MAPPING[context_text]

    # Prepare the request payload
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

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        result = response.json()
        output_data = result['outputs'][0]['data'][0]
        
        # Decode base64 string to binary
        audio_binary = base64.b64decode(output_data)
        
        # Convert binary to AudioSegment
        audio_segment = AudioSegment.from_wav(BytesIO(audio_binary))
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            audio_segment.export(temp_file.name, format="wav")
            temp_file_path = temp_file.name
            logging.info(f"Saved multilingual TTS output to: {temp_file_path}")
    
        return temp_file_path

    except requests.exceptions.RequestException as e:
        logging.error(f"Error during inference: {e}")
        raise

def callback(user_data, result, error):
    if error:
        user_data.append(error)
    else:
        user_data.append(result)

# Add the new Magpie client function
async def triton_magpie_client(context_audio_filepath, text, context_text, temperature=0.50, cfg_scale=2.5, topk=80):
    """Client for Magpie TTS model"""
    print(f"{context_audio_filepath} - {text}")
    
    # NVCF API endpoint
    url = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/3976a436-c1fe-448d-ad97-250711c4c739"
    
    # Get API key from environment variable
    api_key = os.environ.get("NGC_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NGC_API_KEY or NVIDIA_API_KEY environment variable not set")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # Handle file or context_text case
    if context_audio_filepath and context_audio_filepath != "None":
        try:
            # Load audio with pydub
            audio = AudioSegment.from_file(context_audio_filepath)
            # Convert to WAV format with required parameters
            audio = audio.set_frame_rate(22050).set_channels(1).set_sample_width(2)
            # Export to bytes buffer
            buffer = io.BytesIO()
            audio.export(buffer, format="wav")
            # Convert to base64
            context_audio_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            context_text = "None"  # When using file, context_text should be None
        except Exception as e:
            logging.error(f"Error converting audio to base64: {str(e)}")
            raise
    else:
        context_audio_base64 = "None"
        # Use the full context string from the mapping if available
        if context_text in MAGPIE_VOICES_MAPPING:
            context_text = MAGPIE_VOICES_MAPPING[context_text]

    # Prepare the request payload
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

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        result = response.json()
        output_data = result['outputs'][0]['data'][0]
        
        # Decode base64 string to binary
        audio_binary = base64.b64decode(output_data)
        
        # Convert binary to AudioSegment
        audio_segment = AudioSegment.from_wav(BytesIO(audio_binary))
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            audio_segment.export(temp_file.name, format="wav")
            temp_file_path = temp_file.name
            logging.info(f"Saved Magpie TTS output to: {temp_file_path}")
        
        return temp_file_path

    except requests.exceptions.RequestException as e:
        logging.error(f"Error during inference: {e}")
        raise

# Update the process_input function to use the appropriate client
async def process_input(audio_file, text_input, temperature=0.8, cfg_scale=1.8, topk=80, context_text=None, language="english"):
    """Process TTS input using MultilingualTTS model"""
    try:
        # Backend expects full language names, not codes
        # Just use the language as-is: "english", "spanish", "french", etc.
        logging.info(f"Processing TTS with language: {language}")
        
        # Get full context string from display name
        if context_text and context_text in VOICE_CONTEXT_MAPPING:
            full_context = get_voice_context(context_text)
            logging.info(f"Using voice: {context_text} -> {full_context[:100]}...")
        else:
            full_context = context_text if context_text else "None"
        
        logging.info(f"Processing TTS - Language: {language}, Text: {text_input[:50]}...")
        
        audio_path = await triton_multilingual_client(
            context_audio_filepath=audio_file if audio_file else "None",
            text=text_input,
            language=language,  # Send full name: "english", "spanish", "french", etc.
            context_text=full_context,
            temperature=temperature,
            cfg_scale=cfg_scale,
            topk=topk
        )

        # Return the path to the temporary WAV file
        return [audio_path, gr.update(interactive=True), gr.update(interactive=True)]
    except Exception as e:
        logging.error(f"Error in TTS processing: {str(e)}")
        return [None, get_initial_button_state(), get_initial_button_state()]


def save_audio_to_tempfile(audio_bytes):
    if audio_bytes is None:
        return None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        # If audio_bytes is a base64-encoded string, decode it
        if isinstance(audio_bytes, str):
            audio_bytes = base64.b64decode(audio_bytes)
        tmp_file.write(audio_bytes)
        tmp_file.flush()
        return tmp_file.name  # Return the file path


def generate_audio(utterance_text, emotion, actor_name):
    url = 'http://tts-service:8000/v1/a2tts/generate_audio'

    db_transcript, sample_audio = get_transcript_and_audio(actor_name, emotion)
    logging.info("Here is the transcript: %s", db_transcript)
    sample_filepath = save_audio_to_tempfile(sample_audio)
    sample_filename = os.path.basename(sample_filepath)

    if not os.path.isfile(sample_filepath):
        raise FileNotFoundError(f"Emotion sample file not found: {sample_filepath}")

    _transcript = db_transcript if db_transcript else ''

    with open(sample_filepath, 'rb') as f:
        files = {'file': (sample_filename, f, 'audio/wav')}
        data = {
            'text': utterance_text,
            'transcript': _transcript
        }
        response = requests.post(url, files=files, data=data)
    
    response.raise_for_status()
    result = response.json()
    base64_audio = result.get('tts_output_base64')
    transcript = result.get('transcript')

    if not base64_audio:
        raise ValueError("No audio data found in the TTS response.")

    audio_data = base64.b64decode(base64_audio)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio_file:
        temp_audio_file.write(audio_data)
        temp_audio_filepath = temp_audio_file.name

    return temp_audio_filepath, sample_filepath, transcript


def process_input_emotions(actor_name, sentence):
    try:
        utterances = detect_emotions(sentence)
        logging.info("Process Input Emotions - These are the utterances passed: %s", utterances)
    except Exception as e:
        return [f"Error during emotion detection: {e}"], None

    audio_outputs = []
    for utterance_info in utterances:
        utterance_text = utterance_info.get('utterance')
        emotion = utterance_info.get('emotion')
        logging.info("Process Input Emotions - Utterance Text: %s, emotion: %s", utterance_text, emotion)
        try:
            audio_file, sample_audio_file, transcript = generate_audio(utterance_text, emotion, actor_name)
            audio_outputs.append({
                "audio_file_path": audio_file, 
                "sample_file_path": sample_audio_file, 
                "emotion": f"{emotion.capitalize()}", 
                "utterance_text": f"{utterance_text}", 
                "transcript": transcript
            })
        except Exception as e:
            logging.info("There was an issue processing the file: %s", e)
            audio_outputs.append({
                "audio_file_path": None, 
                "sample_file_path": None, 
                "emotion": None, 
                "utterance_text": None, 
                "transcript": None
            })
    return audio_outputs


def generate_audio_html(actor_name, sentence):
    audio_data = process_input_emotions(actor_name, sentence)
    logging.info(f"Generate Audio HTML: This is the audio data: {audio_data}")
    # Rest of the function remains the same...


def lufs_normalize(sound, target_lufs):
    """
    Normalize given audio segment to target LUFS.

    :param sound: The AudioSegment instance to normalize.
    :param target_lufs: The desired loudness in LUFS.
    :return: A new AudioSegment instance with adjusted volume.
    """
    # Convert AudioSegment to numpy array
    samples = np.array(sound.get_array_of_samples())
    # Get sample rate
    sample_rate = sound.frame_rate
    # Create a meter
    meter = pyln.Meter(sample_rate)
    # Measure the loudness first
    loudness = meter.integrated_loudness(samples.astype(np.float32))
    # Calculate the gain needed
    loudness_normalized_audio = pyln.normalize.loudness(samples, loudness, target_lufs)
    # Convert back to AudioSegment
    normalized_sound = sound._spawn(loudness_normalized_audio.astype(np.int16).tobytes())
    return normalized_sound


def match_target_amplitude(sound, target_dBFS):
    """
    Normalize given audio segment to a target amplitude in dBFS.

    :param sound: The AudioSegment instance to normalize.
    :param target_dBFS: The desired amplitude in dBFS (decibels relative to full scale).
    :return: A new AudioSegment instance with adjusted volume.
    """
    change_in_dBFS = target_dBFS - sound.dBFS
    return sound.apply_gain(change_in_dBFS)


def create_final_wav_file(wav_files, target_loudness=-20.0, use_lufs=False):
    logging.info(f"These are the wav files: {len(wav_files)}, {type(wav_files[0])}")
    logging.info("These are the wav files: wav_files[0]")
    try:
        combined = AudioSegment.empty()
        for wav_file in wav_files:
            audio = AudioSegment.from_wav(wav_file)
            if use_lufs:
                # Normalize using LUFS
                normalized_audio = lufs_normalize(audio, target_loudness)
            else:
                # Normalize using dBFS
                normalized_audio = match_target_amplitude(audio, target_loudness)
            combined += normalized_audio

        # Prevent clipping in the final audio
        if combined.max_dBFS > 0:
            combined = combined.apply_gain(-combined.max_dBFS)

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_file_name = temp_file.name
        temp_file.close()

        combined.export(temp_file_name, format='wav')

        return temp_file_name
    except Exception as e:
        logging.error(f"An error occurred while stitching WAV files: {e}")
        return None


async def synthesize_with_chris(text_input, transcript_input, selected_audio_file):
    if selected_audio_file:
        try:
            result = await process_input(selected_audio_file, text_input, transcript_input)
            return result
        except Exception as e:
            return "Error processing audio: " + str(e)
    else:
        return "No recording selected for synthesis or failed to process the audio data."


def _save_recording(actor_name, emotion):
    # Get transcript and audio base64 from the database
    transcript, audio_base64 = get_recording_data(actor_name, emotion)
    if audio_base64:
        # Save the base64 audio to a wav file
        logging.info("This is the audio, %s", audio_base64[:100])
        audio_path = save_audio_to_tempfile(audio_base64)
        return transcript, audio_path
    else:
        logging.info("No audio found")
        return "No audio found", None


# async def generate_dialogue(
#     wiki_title,
#     presenter_input,
#     expert_input,
#     questions=None,
#     is_guest=False,
#     guest_input=None,
#     guest_name=None,
#     expert_blunders=None
# ):
#     try:
#         presenter_traits = f"These are further traits of the presenter personality: {presenter_input}." if presenter_input else ""
#         expert_traits = f"These are further traits of the expert personality: {expert_input}." if expert_input else ""
#         guest_traits = f"These are further traits of the expert personality: {guest_input}." if guest_input else ""
#
#         # 1) Fetch Wikipedia content (this is synchronous in this example)
#         markdown_content = fetch_wikipedia_page(wiki_title)
#
#     except ValueError as e:
#         # Return or raise an error
#         logging.error(f"Error fetching Wikipedia page: {e}")
#         return None, None
#
#     # 2) Build input and call the chain (also presumably synchronous)
#     if not is_guest:
#         data = debate_chain.invoke({
#             "topic_text": markdown_content,
#             "presenter_name": "Chris Alexiuk",
#             "expert_name": "Sven Chilton",
#             "presenter_traits": presenter_traits,
#             "expert_traits": expert_traits,
#             "questions": questions,
#         })
#     else:
#         data = debate_three_chain.invoke({
#             "topic_text": markdown_content,
#             "presenter_name": "Chris Alexiuk",
#             "expert_name": "Sven Chilton",
#             "guest_name": guest_name,
#             "presenter_traits": presenter_traits,
#             "expert_traits": expert_traits,
#             "guest_traits": guest_traits,
#             "expert_blunders": expert_blunders
#         })
#
#     logging.info("Chain output: %s", data)
#
#     # 3) Prepare the debate lines
#     debate_list_dicts = [sentence.dict() for sentence in data.debate_list]
#     debate_title = data.debate_title
#
#     # 4) Generate audio for each utterance in parallel
#     tasks = []
#     for idx, line in enumerate(debate_list_dicts):
#         utterance_text = line["utterance"]
#         emotion = line["emotion"].value
#         actor_name = line["speaker_name"]
#
#         if actor_name == "Presenter":
#             _actor_name = "Chris Alexiuk"
#         elif actor_name == "Expert":
#             _actor_name = "Sven Chilton"
#         else:
#             _actor_name = guest_name or "Guest"
#
#         # Here we assume generate_audio is async
#         tasks.append(asyncio.create_task(generate_audio(utterance_text, emotion, _actor_name)))
#
#     # Execute all TTS calls concurrently
#     results = await asyncio.gather(*tasks, return_exceptions=True)
#
#     # 5) Build list of successful audio files
#     audio_clips = []
#     for i, res in enumerate(results):
#         if isinstance(res, Exception):
#             logging.error(f"Audio generation failed for line {i}: {res}")
#             # Decide whether you want to skip or raise
#             continue
#
#         audio_file, sample_audio_file, transcript = res
#         audio_clips.append(audio_file)
#
#     # 6) Combine audio clips into a final file
#     # create_final_wav_file is presumably synchronous. If it's slow, wrap in run_in_threadpool:
#     final_audio_file = create_final_wav_file(audio_clips)
#
#     return final_audio_file, debate_title


async def suggest_guest_from_document(markdown_content: str) -> str:
    """Analyze document content and suggest a guest name using OpenAI."""
    try:
        # Initialize OpenAI LLM with configurable endpoint and model
        llm = ChatOpenAI(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o"),
            base_url=os.environ.get("OPENAI_BASE_URL"),  # Optional, defaults to OpenAI
            temperature=0,
            api_key=os.environ.get("OPENAI_API_KEY")
        )
        
        prompt = ChatPromptTemplate.from_messages([("system", """Based on the following document content, suggest a the name of the author of the document. 
        
        Only return the name, no other text.
        
        Document content:
        {markdown_content}
        
        Guest name:""")])
        
        logging.info(f"Analyzing document content to suggest guest name")
        chain = prompt | llm
        response = await chain.ainvoke({"markdown_content": markdown_content[:2000]})
        logging.info(f"Suggested guest name: {response}")
        guest_name = response.content.strip()
        logging.info(f"Suggested guest name: {guest_name}")
        return guest_name
    except Exception as e:
        logging.error(f"Error suggesting guest name: {e}")
        return ""


def get_context():
    return """ 
    Woody Allen

Woody Allen (born Allen Stewart Konigsberg; November 30, 1935)[a] is an American filmmaker, actor, and comedian whose career spans over fifty years. He has won the Academy Award three times, and many others in his very long career. His many works and his cerebral movie style, mixing satire and humor, have made him one of the most respected movie directors in the modern era. Allen writes and directs his movies and has also acted in most of them. To inspire himself for his movies, Allen uses literature, philosophy, psychology, Judaism, European cinema, and New York City, where he was born and has lived all life.

Early life
Allen was born at Mount of Eden Hospital in The Bronx,[3][4] He was raised in Brooklyn, New York City. His parents were Nettie (born Cherrie; November 8, 1906 – January 27, 2002), a bookkeeper at her family's delicatessen, and Martin Konigsberg (December 25, 1900 – January 13, 2001), a jewelry engraver and waiter.[5] His family was Ashkenazi Jewish; his grandparents immigrated from Russia and Austria, and spoke Yiddish, Hebrew, and German.[6][7] Both parents were born and raised on the Lower East Side of Manhattan.[6] Allen has a sister, Letty, who was born in 1943, and was raised in Midwood, Brooklyn.[8]

Career
Allen started writing scripts for The Ed Sullivan Show, The Tonight Show and other television shows when he was 19. He started working as a comedian in 1961. His first movie, What's New Pussycat?, was released in 1965. In 1966 he wrote his first play, the Broadway play Don't Drink the Water. In 1986 Allen's movie Hannah and Her Sisters made $18 million.

Personal life
Allen is a vociferous atheist, but of Jewish descent.[9]

Allen has had three wives. He dated Mia Farrow for 12 years. However, they never married and lived in different houses. Allen and Farrow adopted Dylan and Mosche Farrow together. Mia said in 1994 that Allen molested her 7-year-old daughter, Dylan Farrow.[10] In February 2014 an open letter by Dylan was published by the New York Times. In the letter, Dylan said that Allen had molested her. Her brother Mosche, who is now known as Moses Farrow, said that Allen did not molest her.[11] Allen said the allegations were "untrue and disgraceful".[12] On February 7, 2014, Allen wrote a response to Dylan in the New York Times.[13]

In 1992 Farrow realized that Allen was cheating on her with her adopted daughter Soon-Yi Previn. She found naked pictures of Soon-yi in Allen's house. Farrow and Allen broke up.[14] In 1997 Allen married Previn.[15] Previn and Allen have two adopted daughters.
    """


def get_voices():
    """Get list of available voices from MongoDB."""
    if not MONGODB_AVAILABLE or db_audio is None:
        logging.error("MongoDB is not available or db_audio is not initialized")
        return []
    
    try:
        collection = db_audio["audio_prompts_a2flow"]
        # Aggregate to count entries per actor_name
        pipeline = [
            {"$group": {
                "_id": "$actor_name",
                "count": {"$sum": 1},
                "emotions": {"$addToSet": "$emotion"}  # Collect unique emotions
            }},
            {"$match": {
                "count": {"$gt": 0}  # Filter for actors with more than 35 entries
            }},
            {"$sort": {"_id": 1}}  # Sort by actor name
        ]

        result = list(collection.aggregate(pipeline))
        voices = [doc["_id"] for doc in result]

        logging.info(f"Found {len(voices)} voices")
        for doc in result:
            logging.info(f"Actor: {doc['_id']}, Count: {doc['count']}, Emotions: {doc['emotions']}")

        return voices if voices else []
    except Exception as e:
        logging.error(f"Error getting voices: {str(e)}")
        return []


def refresh_actor_choices():
    new_choices = get_voices()
    try:
        return gr.update(choices=new_choices)
    except AttributeError:
        return {'choices': new_choices}


def handle_import(audio_input, actor_name_input, emotion_input):
    if not audio_input:
        return gr.update(value="Error: No audio input provided", visible=True)
    if not actor_name_input:
        return gr.update(value="Error: Please provide an actor name", visible=True)

    try:
        # Get transcript from the transcript input box if using a2flow
        transcript = None
        if transcript_input and transcript_input.value:
            transcript = transcript_input.value.strip()
            logging.info(f"Using provided transcript for {actor_name_input}: {transcript}")
        else:
            # Generate transcript if not provided
            try:
                transcript = transcribe_audio(audio_input)
                logging.info(f"Generated transcript for {actor_name_input}: {transcript}")
            except Exception as e:
                logging.warning(f"Failed to generate transcript: {str(e)}")

        # Create audio document with transcript if available
        audio_document = {
            'actor_name': actor_name_input,
            'emotion': emotion_input,
            'timestamp': datetime.now()
        }
        
        # Always include transcript field, even if None
        audio_document['transcription'] = transcript

        message, success = process_and_store_audio(
            audio_input, 
            actor_name_input, 
            emotion_input, 
            audio_document
        )

        if success:
            # Update both the status and the voices dropdown
            return [
                gr.update(value=message, visible=True),  # status message
                gr.update(choices=get_voices())  # refresh dropdown
            ]
        else:
            return [
                gr.update(value=f"Failed to save voice: {message}", visible=True),
                gr.update()  # no change to dropdown
            ]
    except Exception as e:
        return [
            gr.update(value=f"An error occurred: {str(e)}", visible=True),
            gr.update()  # no change to dropdown
        ]


def save_podcast_to_mongodb(audio_file_path, _debate_title, *args):
    collection = db_audio["full_podcasts"]
    # Read the audio file in binary mode
    with open(audio_file_path, 'rb') as audio_file:
        audio_data = audio_file.read()

    # Encode the audio data to base64
    audio_base64 = base64.b64encode(audio_data).decode('ascii')

    # Create a document to insert into MongoDB
    audio_document = {
        'podcast_title': _debate_title,
        'podcast_data': list(args),
        'audio_data_base64': audio_base64
    }

    # Insert the document into the MongoDB collection
    result = collection.insert_one(audio_document)

    # Return a confirmation message
    return f"Audio saved to MongoDB with id {str(result.inserted_id)}"


# Initialize OpenAI client (make sure OPENAI_API_KEY is in environment variables)
client = OpenAI()


def get_random_long_sentence(language="english"):
    """Generate a random sentence using OpenAI's GPT model"""
    try:
        # Map UI language selection to full language names
        language_map = {
            "english": "English",
            "spanish": "Spanish",
            "french": "French",
            "german": "German",
            "italian": "Italian",
            "mandarin": "Mandarin Chinese",
            "vietnamese": "Vietnamese"
        }
        full_language = language_map.get(language, "English")

        topics = [
            "technology", "nature", "space exploration", "history",
            "art", "music", "science", "philosophy", "food",
            "travel", "sports", "literature"
        ]
        topic = random.choice(topics)

        prompts = [
            f"Generate an interesting sentence in {full_language} about {topic} that would be good for testing text-to-speech. Include some emotion or descriptive language.",
            f"Create a thought-provoking statement in {full_language} about {topic} that would showcase voice synthesis capabilities.",
            f"Write an engaging sentence in {full_language} about {topic} that combines facts with imaginative language.",
            f"Compose a natural-sounding sentence in {full_language} about {topic} that would be interesting to hear in different voices."
        ]

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": f"You are a creative writer generating diverse and engaging sentences in {full_language} for voice synthesis testing. Vary your style and tone. Ensure the output is completely in {full_language}."},
                {"role": "user", "content": random.choice(prompts)}
            ],
            temperature=0.9,
            max_tokens=200,
            presence_penalty=0.6,
            frequency_penalty=0.6
        )

        generated_text = response.choices[0].message.content.strip()

        if not generated_text.endswith(('.', '!', '?')):
            generated_text += '.'

        return generated_text
    except Exception as e:
        logging.error(f"Error generating text with OpenAI: {str(e)}")
        return "Error generating text. Please try again."


def create_empty_audio():
    """Create a silent audio sample to initialize the audio component with proper height"""
    sample_rate = 22050
    duration = 3  # 3 seconds of silence
    empty_audio = np.zeros(int(sample_rate * duration))
    return (sample_rate, empty_audio)


def get_all_voices(model=None):
    """Get both saved voices and predefined emotion voices"""
    logging.info(f"Getting voices for model: {model}")
    saved_voices = get_voices()
    logging.info(f"Retrieved saved voices: {saved_voices}")
    if model in ["Magpie-TTS", "MultilingualTTS"]:
        emotion_voices = [e.value for e in ContextText]
        logging.info(f"Adding emotion voices for {model}: {len(emotion_voices)} voices")
        return saved_voices + emotion_voices
    logging.info("Returning only saved voices for a2flow")
    return saved_voices

    # Initialize voices once
    def initialize_voices():
        voices_cache = {}
        for model in ["Magpie-TTS", "MultilingualTTS", "a2flow"]:  # Add all model types
            voices_cache[model] = get_all_voices(model)
        return voices_cache

    # Initialize voices once
    all_voices = initialize_voices()
    initial_model = "Magpie-TTS"  # Set initial model explicitly
    initial_voices = all_voices[initial_model]

    def update_voices(model):
        voices = all_voices[model]
        return [
            gr.update(choices=voices),
            gr.update(choices=voices),
            gr.update(choices=voices)
        ]

    model_dropdown.change(
        fn=update_voices,
        inputs=[model_dropdown],
        outputs=[presenter_voice, expert_voice, guest_voice]
    )

nv_theme = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#F4FFE6",
        c100="#E6FFC7",
        c200="#D1FF99",
        c300="#B8FF66",
        c400="#9EFF33",
        c500="#76B900",  # NVIDIA green
        c600="#669F00",
        c700="#558600",
        c800="#446C00",
        c900="#335200",
        c950="#223700"
    ),
    secondary_hue=gr.themes.Color(
        c50="#F4FFE6",
        c100="#E6FFC7",
        c200="#D1FF99",
        c300="#B8FF66",
        c400="#9EFF33",
        c500="#76B900",
        c600="#669F00",
        c700="#558600",
        c800="#446C00",
        c900="#335200",
        c950="#223700"
    ),
    neutral_hue=gr.themes.Color(
        c50="#f9fafb",
        c100="#f3f4f6",
        c200="#e5e7eb",
        c300="#d1d5db",
        c400="#9ca3af",
        c500="#6b7280",
        c600="#4b5563",
        c700="#374151",
        c800="#1f2937",
        c900="#111827",
        c950="#030712"
    ),
    font=gr.themes.GoogleFont("Source Sans Pro"),
    font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
)

def get_current_views():
    """Get current view count without incrementing"""
    logging.info("Refreshing view count...")
    doc = page_views.find_one({"_id": "main_page"})
    current_views = doc.get('views', 0) if doc else 0
    logging.info(f"Current view count: {current_views}")
    nvidia_logo = f"""<img src="https://upload.wikimedia.org/wikipedia/commons/a/a4/NVIDIA_logo.svg" 
        style="display:inline-block;
        vertical-align:middle;
        height:16px;
        width:auto;
        margin-right:4px">"""
    return f"<p style='color: #76B900; text-align: center'>{nvidia_logo} {current_views:,} views</p>"

def increment_page_views():
    """Increment the page view counter and return total views"""
    logging.info("Incrementing view count...")
    result = page_views.update_one(
        {"_id": "main_page"},
        {"$inc": {"views": 1}, 
         "$setOnInsert": {"first_view": datetime.utcnow()}},
        upsert=True
    )
    doc = page_views.find_one({"_id": "main_page"})
    new_count = doc.get('views', 0)
    logging.info(f"View count incremented. New count: {new_count}")
    return new_count

# Build Gradio interface with Blocks
with gr.Blocks(theme=nv_theme, css="""
    .nvidia-button {
        background-color: #76B900 !important;
        border: none !important;
        color: white !important;
        padding: 10px 20px !important;
        font-size: 16px !important;
        cursor: pointer !important;
        border-radius: 4px !important;
    }
    .nvidia-button:hover {
        background-color: #8AD000 !important;
        color: white !important;
    }
    /* Style all primary buttons */
    button.primary {
        background-color: #76B900 !important;
        border: none !important;
    }
    button.primary:hover {
        background-color: #8AD000 !important;
    }
    .debate-table {
        margin-top: 20px !important;
    }
    .debate-table > div {
        max-height: 500px !important;
        overflow-y: auto !important;
    }
    .debate-table td {
        padding: 10px !important;
        vertical-align: top !important;
    }
    .debate-table tr:nth-child(even) {
        background-color: #f5f5f5 !important;
    }
""") as interface:
    gr.Markdown("""
        # 🌍 NVIDIA Magpie Multilingual TTS - Text-to-Speech in 7 Languages
    """)

    interface.css = """
    /* Title styling */
    h1 {
        color: #76b900;  /* NVIDIA green */
        margin-bottom: 4px;
        font-size: 28px;
        font-weight: 600;
    }

    /* Text input styling */
    textarea.gr-text-input {
        background-color: white !important;
    }

    /* Additional selectors to ensure white background */
    .gr-box, 
    .gr-panel,
    .gr-input-label ~ div,
    .gr-input {
        background-color: white !important;
    }
    
    /* Target the container of the textarea */
    .gr-form {
        background-color: white !important;
    }

    /* Center the generate text button container */
    .generate-text-container {
        display: flex !important;
        justify-content: center !important;
        # align-items: center !important;
        min-height: 40px !important;  /* Give some minimum height for vertical centering */
    }

    .generate-text-btn {
        margin: 0 !important;
        padding: 0 15px !important;
        height: 36px !important;
        width: auto !important;
        background: #76B900 !important;
        color: white !important;
        border-radius: 4px !important;
        font-size: 0.9em !important;
        border: none !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important;
    }

    .generate-text-btn:hover {
        background: #5c9100 !important;  /* Slightly darker shade for hover */
    }

    #custom_button, #generate_button {
        background-color: #76b900;
        color: white;
        border: none;
        padding: 10px 20px;
        font-size: 16px;
        cursor: pointer;
        height: 40px !important;
        min-height: 40px !important;
        max-height: 40px !important;
        line-height: 20px !important;
        width: 100%;
        box-sizing: border-box !important;
    }

    #custom_button:hover, #generate_button:hover {
        background-color: #45a049;
    }

    /* Generate text row styling */
    .generate-text-row {
        display: flex !important;
        justify-content: flex-end !important;
        margin-bottom: 8px !important;
    }

    /* Feedback buttons styling */
    .feedback-row {
        justify-content: center !important;
        gap: 10px !important;
    }

    .feedback-button {
        background-color: white !important;
        min-width: 32px !important;
        width: 32px !important;
        max-width: 32px !important;
        padding: 4px !important;
        font-size: 20px !important;
        border-radius: 4px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    /* Audio output styling */
    .audio-output {
        min-height: 100px !important;
        margin-bottom: 1rem !important;
    }
    """
    with gr.Sidebar():
        # gr.Markdown("<br>")
        with gr.Column():
            # Push everything else up
            # gr.Markdown("<br>" * 1)
            # Add view counter with NVIDIA logo
            view_counter = gr.Markdown("", elem_classes="view-counter")
            
            def update_view_counter():
                views = increment_page_views()
                nvidia_logo = f"""<img src="https://upload.wikimedia.org/wikipedia/commons/a/a4/NVIDIA_logo.svg" 
                    style="display:inline-block;
                    vertical-align:middle;
                    height:16px;
                    width:auto;
                    margin-right:4px">"""
                return f"<p style='color: #76B900; text-align: center'>{nvidia_logo} {views:,} views</p>"
            
            # Initial load - increment counter
            interface.load(
                fn=update_view_counter,
                outputs=view_counter
            )
        gr.Markdown("<br>" * 2)
        gr.Markdown("### Multilingual TTS Settings")
        gr.Markdown("<br>")
        
        # Language selection for MultilingualTTS
        language_dropdown = gr.Dropdown(
            choices=["english", "spanish", "french", "german", "italian", "mandarin", "vietnamese"],
            value="english",
            label="Language",
            container=True,
            visible=True
        )
        
        # Voice selection dropdown - dynamically populated based on language
        english_voices = get_voices_for_language("english")
        context_text_dropdown = gr.Dropdown(
            label="Select Voice (type to search)",
            choices=english_voices,  # Start with English voices
            value=english_voices[0] if english_voices else None,  # Pre-select first voice
            interactive=True,
            visible=True,
            allow_custom_value=False,
            filterable=True  # Enable search/autocomplete
        )
        
        # Update voice dropdown when language changes
        language_dropdown.change(
            fn=update_voice_dropdown,
            inputs=[language_dropdown],
            outputs=[context_text_dropdown]
        )

        gr.Markdown("<br>")
        with gr.Column(visible=True) as params_row:
            gr.Markdown("### Settings")
            temperature = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.6,
                step=0.1,
                label="Temperature",
                info="Controls randomness",
                container=True
            )
            cfg_scale = gr.Slider(
                minimum=1.0,
                maximum=3.0,
                value=2.5,
                step=0.1,
                label="CFG Scale",
                info="Prompt following",
                container=True
            )
            topk = gr.Slider(
                minimum=0,
                maximum=100,
                value=80,
                step=1,
                label="Top K",
                info="Token sampling",
                container=True
            )

        # Model-specific settings removed - only MultilingualTTS now

    with gr.Tab("Text-to-Speech"):
        with gr.Accordion("ℹ️ How to Use This Tool", open=False):
            gr.Markdown("""
                1. **Enable Microphone in Chrome**:
                   - Chrome blocks audio on HTTP by default
                   - To enable it, paste this in Chrome: `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
                   - Add this URL: `http://gemini.nvidia.com:7861`
                   - Set it to "Enabled"
                   - Click "Save" at the bottom of the page
                   - Refresh the page - microphone will now work!
              
                2. **Select Language** (in sidebar):
                   - Choose from 7 supported languages: English, Spanish, French, German, Italian, Mandarin, Vietnamese
                   - Select a predefined voice or upload your own audio
                
                3. **Input Your Voice**:
                   - Upload an audio file or record directly using the microphone
                   - Or select a predefined voice from the dropdown
                
                4. **Enter Text**:
                   - Type or generate random text to convert to speech
                   - Use the 📝 button to generate sample text in the selected language
                
                5. **Adjust Settings** (in sidebar):
                   - Temperature: Controls randomness (default: 0.8)
                   - CFG Scale: Adjusts prompt following (default: 1.8)
                   - Top K: Affects token sampling (default: 80)
                
                6. **Generate Audio**:
                   - Click "Generate Audio" to create speech in your selected language
                   - Download the generated audio or provide feedback
            """)

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Upload your voice")
                with gr.Row():
                    with gr.Column():
                        saved_voices_dropdown = gr.Dropdown(
                            label="Load Saved Voice",
                            choices=get_voices(),
                            value=None,
                            interactive=True
                        )
                        refresh_voices_button = gr.Button("🔄 Refresh", size="sm")

                with gr.Row():
                    with gr.Column():
                        audio_input = gr.Audio(
                            label="Input Audio (Optional - or select a voice below)",
                            type="filepath",
                            sources=["microphone", "upload"],
                            visible=True,
                            show_download_button=True
                        )

                with gr.Group():
                    with gr.Row(equal_height=True, elem_classes="generate-text-row"):
                        with gr.Column(elem_classes="generate-text-container"):
                            generate_text_btn = gr.Button("📝 Generate Random Text", elem_classes="generate-text-btn")
                    text_input = gr.Textbox(
                        label="Text Input",
                        placeholder="Enter the text you want to convert to speech...",
                        lines=6,
                        show_label=False
                    )

                with gr.Row():
                    generate_button = gr.Button("🎙️ Generate Audio", elem_id="generate_button", size="lg", scale=1)

            with gr.Column(scale=2):
                gr.Markdown("### Save Your Voice")
                with gr.Row():
                    with gr.Column():
                        tts_output = gr.Audio(
                            label="Generated Audio",
                            type="numpy",
                            autoplay=False,
                            streaming=False,
                            sources=[],
                            value=None,
                            elem_classes="audio-output",
                            show_download_button=True,
                            show_share_button=False
                        )
                with gr.Row(elem_classes="feedback-row"):
                    thumbs_up = gr.Button("👍", size="sm", elem_classes="feedback-button", interactive=False)
                    thumbs_down = gr.Button("👎", size="sm", elem_classes="feedback-button", interactive=False)
                feedback_status = gr.Textbox(
                    label="Feedback Status",
                    interactive=False,
                    visible=False
                )

                actor_name_input = gr.Textbox(
                    placeholder="Enter actor name...", 
                    label="Actor Name",
                    lines=2
                )
                import_status = gr.Textbox(
                    label="Import Status",
                    interactive=False,
                    visible=True
                )
                with gr.Row():
                    submit_button = gr.Button("Save your voice to the voices library", elem_id="custom_button", size="lg", scale=1)

        # Update text generation click handler
        generate_text_btn.click(
            fn=lambda l: get_random_long_sentence(l),
            inputs=[language_dropdown],
            outputs=text_input
        )

        def update_context_dropdown(audio_value):
            return gr.update(
                interactive=audio_value is None,
                value=None if audio_value else context_text_dropdown.value
            )

        def validate_and_convert_audio(audio_file):
            """
            Validates and converts audio file to: WAV, 16-bit, mono
            Returns: Path to valid audio file or None if validation/conversion fails
            """
            try:
                # Log original file information
                audio = AudioSegment.from_file(audio_file)
                logging.info(f"Audio file info:")
                logging.info(f"- Sample rate: {audio.frame_rate} Hz")
                logging.info(f"- Channels: {audio.channels}")
                logging.info(f"- Sample width: {audio.sample_width * 8} bits")
                logging.info(f"- Duration: {len(audio) / 1000.0:.2f} seconds")
                
                # Check if file already meets requirements
                if (audio.channels == 1 and 
                    audio.sample_width == 2):
                    logging.info("Audio file already meets requirements")
                    return audio_file
                
                logging.info("Converting audio to required format...")
                # Convert to required format
                audio = audio.set_channels(1)        # Convert to mono
                audio = audio.set_sample_width(2)    # Convert to 16-bit
                
                # Save to temporary file
                temp_path = tempfile.mktemp(suffix='.wav')
                audio.export(temp_path, format='wav')
                
                # Verify the conversion
                info = sf.info(temp_path)
                if info.channels != 1 or info.subtype != 'PCM_16':
                    raise ValueError("Converted file does not meet requirements.")
                    
                logging.info("Audio conversion successful")
                return temp_path
            except Exception as e:
                logging.error(f"Error validating/converting audio: {str(e)}")
                return None

        async def handle_audio_upload(audio_file):
            """Handle audio upload by updating context dropdown - no transcription for MultilingualTTS"""
            if not audio_file:
                return gr.update(interactive=True, value=None)  # context_text_dropdown
                
            try:
                logging.info("=== Audio File Uploaded ===")
                logging.info(f"Audio file type: {type(audio_file)}")
                
                # When audio is uploaded, disable the voice dropdown
                return gr.update(interactive=False, value=None)  # context_text_dropdown
                
            except Exception as e:
                logging.error(f"Error processing audio: {str(e)}")
                return gr.update(interactive=False, value=None)

        audio_input.change(
            fn=handle_audio_upload,
            inputs=[audio_input],
            outputs=[context_text_dropdown]
        )

        generate_button.click(
            fn=process_input,
            inputs=[
                audio_input,
                text_input,
                temperature,
                cfg_scale,
                topk,
                context_text_dropdown,
                language_dropdown
            ],
            outputs=[
                tts_output,
                thumbs_up,
                thumbs_down
            ]
        )

        submit_button.click(
            fn=handle_import,
            inputs=[audio_input, actor_name_input, gr.State("Narrative")],
            outputs=[import_status, saved_voices_dropdown]
        )

        def load_saved_voice(actor_name):
            """Load a saved voice from MongoDB and return it as audio input"""
            if not actor_name:
                return None
            try:
                collection = db_audio["audio_prompts_a2flow"]
                document = collection.find_one({"actor_name": actor_name})
                if not document or "audio_base64" not in document:
                    return None
                audio_data = base64.b64decode(document["audio_base64"])
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                    temp_file.write(audio_data)
                    temp_file_path = temp_file.name
                return temp_file_path
            except Exception as e:
                logging.error(f"Error loading voice: {str(e)}")
                return None

        saved_voices_dropdown.change(
            fn=load_saved_voice,
            inputs=[saved_voices_dropdown],
            outputs=[audio_input]
        )

        refresh_voices_button.click(
            fn=get_voices,
            outputs=[saved_voices_dropdown]
        )

        def handle_feedback(feedback_type, audio_input, text_input, tts_output, context_text=None, temperature=None, cfg_scale=None, topk=None, language=None):
            try:
                backend_model = "MultilingualTTS"  # Only using MultilingualTTS now
                client = MongoClient(mongo_uri)
                db = client['audio_sources_db']
                feedback_collection = db['user_feedbacks']

                input_audio_base64 = None
                if audio_input:
                    with open(audio_input, "rb") as audio_file:
                        input_audio_base64 = base64.b64encode(audio_file.read()).decode('utf-8')

                output_audio_base64 = None
                if tts_output:
                    sample_rate, audio_array = tts_output
                    with tempfile.NamedTemporaryFile(suffix='.wav') as temp_wav:
                        write(temp_wav.name, sample_rate, audio_array)
                        with open(temp_wav.name, 'rb') as f:
                            output_audio_base64 = base64.b64encode(f.read()).decode('utf-8')

                feedback_doc = {
                    'timestamp': datetime.now(),
                    'feedback_type': feedback_type,
                    'model_info': {
                        'name': backend_model,
                        'temperature': temperature,
                        'cfg_scale': cfg_scale,
                        'topk': topk
                    },
                    'input_data': {
                        'text': text_input,
                        'audio_base64': input_audio_base64,
                        'context_text': context_text
                    },
                    'output_data': {
                        'audio_base64': output_audio_base64
                    }
                }

                feedback_collection.insert_one(feedback_doc)
                buttons_state = gr.update(interactive=False)
                return [
                    gr.update(value=f"Thank you for your {feedback_type} feedback!", visible=True),
                    buttons_state,
                    buttons_state
                ]
            except Exception as e:
                logging.error(f"Error saving feedback: {str(e)}")
                return [
                    gr.update(value=f"Error recording feedback: {str(e)}", visible=True),
                    gr.update(interactive=True),
                    gr.update(interactive=True)
                ]

        thumbs_up.click(
            fn=lambda *args: handle_feedback("positive", *args),
            inputs=[
                audio_input,
                text_input,
                tts_output,
                context_text_dropdown,
                temperature,
                cfg_scale,
                topk,
                language_dropdown
            ],
            outputs=[feedback_status]
        )

        thumbs_down.click(
            fn=lambda *args: handle_feedback("negative", *args),
            inputs=[
                audio_input,
                text_input,
                tts_output,
                context_text_dropdown,
                temperature,
                cfg_scale,
                topk,
                language_dropdown
            ],
            outputs=[feedback_status, thumbs_up, thumbs_down]
        )

    # with gr.Tab("Debate Creation"):
    #     with gr.Row():
    #         with gr.Column(scale=1):
    #             with gr.Column():
    #                 gr.Markdown("### Import Document")
    #                 file_input = gr.File(
    #                     label="Upload Document",
    #                     file_types=[".pdf", ".docx", ".html"],
    #                     type="filepath"
    #                 )
    #                 url_input = gr.Textbox(
    #                     label="Or Enter URL",
    #                     placeholder="https://example.com/document"
    #                 )
    #                 process_button = gr.Button(
    #                     "Process Document",
    #                     variant="primary",
    #                     elem_classes="nvidia-button"
    #                 )
    #                 status_output = gr.Textbox(
    #                     label="Processing Status",
    #                     interactive=False
    #                 )
    #                 with gr.Accordion("Markdown Output", open=False):
    #                     markdown_output = gr.Markdown(
    #                         value="Markdown output will appear here..."
    #                     )
    #         with gr.Column(scale=4):
    #             gr.Markdown("### Debate Participants")
    #             with gr.Row():
    #                 presenter_name = gr.Textbox(
    #                     label="Presenter Name",
    #                     value="Chris Alexiuk",
    #                     placeholder="Enter presenter name",
    #                 )
    #                 presenter_voice = gr.Dropdown(
    #                     label="Presenter Voice",
    #                     choices=get_voices(),
    #                     value="Chris Alexiuk",
    #                     interactive=True
    #                 )
    #             with gr.Row():
    #                 expert_name = gr.Textbox(
    #                     label="Expert Name",
    #                     value="Sven Chilton",
    #                     placeholder="Enter expert name",
    #                 )
    #                 expert_voice = gr.Dropdown(
    #                     label="Expert Voice",
    #                     choices=get_voices(),
    #                     value="Sven Chilton",
    #                     interactive=True
    #                 )
    #             with gr.Row():
    #                 guest_name = gr.Textbox(
    #                     label="Guest Name",
    #                     placeholder="Enter guest name"
    #                 )
    #                 guest_voice = gr.Dropdown(
    #                     label="Guest Voice",
    #                     choices=get_voices(),
    #                     interactive=True
    #                 )

    #             def validate_inputs(file, url):
    #                 if not file and not url:
    #                     return "Please provide either a file or URL"
    #                 if file and url:
    #                     return "Please provide either a file or URL, not both"
    #                 return None

    #             process_button.click(
    #                 fn=lambda f, u: validate_inputs(f, u),
    #                 inputs=[file_input, url_input],
    #                 outputs=status_output,
    #                 api_name=False
    #             ).success(
    #                 fn=process_document,
    #                 inputs=[file_input, url_input],
    #                 outputs=[status_output, markdown_output]
    #             ).success(
    #                 fn=suggest_guest_from_document,
    #                 inputs=[markdown_output],
    #                 outputs=[guest_name]
    #             )

    #             # Load voices once at startup
    #             def initialize_voices():
    #                 voices_cache = {}
    #                 for model in ["Magpie-TTS", "MultilingualTTS", "a2flow"]:  # Add all model types
    #                     voices_cache[model] = get_all_voices(model)
    #                 return voices_cache
                
    #             # Initialize voices once
    #             all_voices = initialize_voices()
    #             initial_model = "Magpie-TTS"  # Set initial model explicitly
    #             initial_voices = all_voices[initial_model]

    #             def update_voices(model):
    #                 voices = all_voices[model]
    #                 return [
    #                     gr.update(choices=voices),
    #                     gr.update(choices=voices),
    #                     gr.update(choices=voices)
    #                 ]

    #             model_dropdown.change(
    #                 fn=update_voices,
    #                 inputs=[model_dropdown],
    #                 outputs=[presenter_voice, expert_voice, guest_voice]
    #             )

    #             with gr.Row():
    #                 debate_model_dropdown = gr.Dropdown(
    #                     choices=["DeepseekFireworks+Mistral", "GPT-4o-Azure", "Personal GPT4o", "Mistral-NV", "Deepseek+Mistral", "Mistral-OCI"],
    #                     value="DeepseekFireworks+Mistral",
    #                     scale=1,
    #                     container=False,
    #                     elem_classes="minimal-dropdown"
    #                 )
    #                 generate_debate_button = gr.Button(
    #                     "Generate Debate",
    #                     variant="primary",
    #                     elem_classes="nvidia-button",
    #                     scale=1
    #                 )
    #                 generate_audio_button = gr.Button(
    #                     "Generate Audio Debate",
    #                     variant="primary",
    #                     elem_classes="nvidia-button",
    #                     scale=1,
    #                     interactive=False
    #                 )

    #             with gr.Column():
    #                 debate_title = gr.Markdown("### Debate Title Will Appear Here")
    #                 debate_state = gr.State(value=None)
    #                 full_audio = gr.Audio(
    #                     label="Complete Debate Audio",
    #                     visible=False,
    #                     show_download_button=True,
    #                     elem_id="debate_audio"
    #                 )
    #                 debate_display = gr.Dataframe(
    #                     headers=["Speaker", "Utterance", "Emotion", "Audio"],
    #                     interactive=False,
    #                     wrap=True,
    #                     elem_classes="debate-table"
    #                 )

    #                 async def generate_and_format_debate(model_choice, presenter, expert, guest, markdown_text, p_voice, e_voice, g_voice):
    #                     try:
    #                         # Convert UI model choice to backend model name
    #                         if model_choice == "GPT-4o-Azure":
    #                             llm_model = "gpt_4o_azure"
    #                         elif model_choice == "Personal GPT4o":
    #                             llm_model = "personal_oai_gpt_4o"
    #                         elif model_choice == "Mistral-NV":
    #                             llm_model = "mistral_nv"
    #                         elif model_choice == "Deepseek+Mistral":
    #                             llm_model = "deepseek_mistral"
    #                         elif model_choice == "Mistral-OCI":
    #                             llm_model = "mistral_oci"
    #                         else:
    #                             llm_model = "deepseek_fw_mistral"
                            
    #                         logging.info(f"Using LLM model: {llm_model}")
                            
    #                         async with aiohttp.ClientSession() as session:
    #                             async with session.post(
    #                                 'http://a2flow-tts:8000/v1/a2tts/generate_textual_debate',
    #                                 json={
    #                                     "presenter_name": presenter,
    #                                     "presenter_voice": p_voice,
    #                                     "expert_name": expert,
    #                                     "expert_voice": e_voice,
    #                                     "guest_name": guest,
    #                                     "guest_voice": g_voice,
    #                                     "topic_text": markdown_text,
    #                                     "llm_model": llm_model
    #                                 }
    #                             ) as response:
    #                                 if response.status == 200:
    #                                     result = await response.json()
    #                                     # Store complete debate data
    #                                     debate_state.value = {
    #                                         "debate_title": result["debate_title"],
    #                                         "debate_list": result["debate_list"]
    #                                     }
    #                                     debate_data = [
    #                                         [u["speaker_name"], u["utterance"], u["emotion"]]
    #                                         for u in result["debate_list"]
    #                                     ]
    #                                     return f"### {result['debate_title']}", debate_data, debate_state.value
    #                                 else:
    #                                     error_text = await response.text()
    #                                     return "### Error Generating Debate", [[
    #                                         "Error",
    #                                         f"Failed to generate debate: {error_text}",
    #                                         "Error"
    #                                     ]], None
    #                     except Exception as e:
    #                         logging.error(f"Error generating debate: {e}")
    #                         return "### Error Generating Debate", [[
    #                             "Error",
    #                             f"Failed to generate debate: {str(e)}",
    #                             "Error"
    #                         ]], None

    #                 async def generate_debate_audio(title, debate_html, complete_debate, model, temp, cfg, topk):
    #                     try:
    #                         logging.info("=== Starting Audio Generation ===")
    #                         logging.info(f"Title: {title}")
    #                         logging.info(f"Model: {model}")
    #                         logging.info(f"Complete debate type: {type(complete_debate)}")
    #                         logging.info(f"Complete debate content: {json.dumps(complete_debate, indent=2)}")
                            
    #                         audio_segments = []  # Initialize at the start
                            
    #                         # Create a copy of the debate data and clean utterances
    #                         cleaned_debate = complete_debate.copy()
    #                         logging.info("Cleaning debate data...")
    #                         if "qa_list" in cleaned_debate:
    #                             logging.info("Converting QA format to debate format")
    #                             # Copy the qa_list to debate_list
    #                             cleaned_debate["debate_list"] = cleaned_debate.pop("qa_list")
                                
    #                             # Ensure the debate_title exists
    #                             if "qa_title" in cleaned_debate:
    #                                 cleaned_debate["debate_title"] = cleaned_debate.pop("qa_title")
    #                             elif "debate_title" not in cleaned_debate:
    #                                 cleaned_debate["debate_title"] = "Untitled Debate"
                                
    #                         for utterance in cleaned_debate["debate_list"]:
    #                             # Remove asterisks from the utterance
    #                             utterance["utterance"] = utterance["utterance"].replace("*", "")
                            
    #                         logging.info(f"Cleaned debate data: {json.dumps(cleaned_debate, indent=2)}")
                            
    #                         # Prepare request data using complete debate data
    #                         request_data = {
    #                             "debate_title": cleaned_debate["debate_title"],
    #                             "debate_list": cleaned_debate["debate_list"],
    #                             "model": model,
    #                             "temperature": float(temp),
    #                             "cfg_scale": float(cfg),
    #                             "topk": int(topk)
    #                         }
                            
    #                         logging.info("Sending audio generation request:")
    #                         logging.info(json.dumps(request_data, indent=2))
                            
    #                         timeout = aiohttp.ClientTimeout(total=3600)  # 1 hour timeout
    #                         async with aiohttp.ClientSession(timeout=timeout) as session:
    #                             async with session.post(
    #                                 'http://a2flow-tts:8000/v1/a2tts/generate_debate_audio',
    #                                 json=request_data
    #                             ) as response:
    #                                 response_text = await response.text()
    #                                 logging.info(f"Response status: {response.status}")
    #                                 logging.info(f"Response text: {response_text}")
                                    
    #                                 if response.status == 200:
    #                                     result = json.loads(response_text)
    #                                     logging.info(f"Processing {len(result['audio_results'])} audio segments")
    #                                     debate_data = []
                                        
    #                                     for i, (utterance, audio) in enumerate(zip(cleaned_debate["debate_list"], result["audio_results"])):
    #                                         logging.info(f"Processing audio segment {i+1}")
    #                                         # Save individual audio to temp file
    #                                         audio_data = base64.b64decode(audio["audio_base64"])
    #                                         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
    #                                             temp_file.write(audio_data)
    #                                             temp_path = temp_file.name
    #                                             audio_segments.append(temp_path)
    #                                             logging.info(f"Saved audio segment {i+1} to {temp_path}")
                                            
    #                                         debate_data.append([
    #                                             utterance["speaker_name"],
    #                                             utterance["utterance"],
    #                                             utterance["emotion"],
    #                                             audio["audio_path"]
    #                                         ])
                                        
    #                                     logging.info(f"Created {len(audio_segments)} audio segments")
    #                                     # Create combined audio file
    #                                     combined_audio = AudioSegment.empty()
    #                                     for i, audio_path in enumerate(audio_segments):
    #                                         logging.info(f"Combining segment {i+1} from {audio_path}")
    #                                         segment = AudioSegment.from_wav(audio_path)
    #                                         # Normalize each segment to target dBFS
    #                                         target_dbfs = -20.0
    #                                         change_in_dbfs = target_dbfs - segment.dBFS
    #                                         normalized_segment = segment.apply_gain(change_in_dbfs)
                                            
    #                                         if len(combined_audio) > 0:
    #                                             combined_audio += AudioSegment.silent(duration=150)
    #                                         # Add to combined audio without pause
    #                                         combined_audio += normalized_segment
                                        
    #                                     # Final normalization of the complete audio
    #                                     if len(combined_audio) > 0:
    #                                         change_in_dbfs = target_dbfs - combined_audio.dBFS
    #                                         combined_audio = combined_audio.apply_gain(change_in_dbfs)
                                        
    #                                     # Save combined audio to temp file
    #                                     with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as combined_file:
    #                                         combined_audio.export(combined_file.name, format="wav")
    #                                         combined_path = combined_file.name
    #                                         logging.info(f"Saved combined audio to {combined_path}")
                                        
    #                                     return debate_data, (22050, np.array(combined_audio.get_array_of_samples()))
    #                                 else:
    #                                     error_msg = f"Server error: {response_text}"
    #                                     logging.error(error_msg)
    #                                     return [[
    #                                         "Error",
    #                                         error_msg,
    #                                         "Error",
    #                                         None
    #                                     ]], None
    #                     except Exception as e:
    #                         logging.error(f"Error generating debate audio: {str(e)}")
    #                         logging.exception("Full traceback:")
    #                         return [[
    #                             "Error",
    #                             f"Failed to generate audio: {str(e)}",
    #                             "Error",
    #                             None
    #                         ]], None
    #                     finally:
    #                         logging.info(f"Cleaning up {len(audio_segments)} temporary files")
    #                         # Cleanup temp files
    #                         for path in audio_segments:
    #                             try:
    #                                 os.unlink(path)
    #                                 logging.info(f"Deleted temporary file: {path}")
    #                             except Exception as e:
    #                                 logging.error(f"Error deleting temporary file {path}: {str(e)}")

    #                 generate_debate_button.click(
    #                     fn=generate_and_format_debate,
    #                     inputs=[
    #                         debate_model_dropdown,
    #                         presenter_name,
    #                         expert_name,
    #                         guest_name,
    #                         markdown_output,
    #                         presenter_voice,
    #                         expert_voice,
    #                         guest_voice
    #                     ],
    #                     outputs=[
    #                         debate_title,
    #                         debate_display,
    #                         debate_state
    #                     ]
    #                 ).then(
    #                     fn=lambda: gr.update(interactive=True),
    #                     outputs=[generate_audio_button]
    #                 )

    #                 generate_audio_button.click(
    #                     fn=generate_debate_audio,
    #                     inputs=[
    #                         debate_title,
    #                         debate_display,
    #                         debate_state,
    #                         model_dropdown,
    #                         gr.State(0.6),
    #                         gr.State(2.5),
    #                         gr.State(80)
    #                     ],
    #                     outputs=[debate_display, full_audio]
    #                 ).then(
    #                     fn=lambda: gr.update(visible=True),
    #                     outputs=[full_audio]
    #                 )

    # with gr.Tab("Q&A Session"):
    #     with gr.Row():
    #         with gr.Column(scale=1):
    #             with gr.Column():
    #                 gr.Markdown("### Import Document")
    #                 file_input_qa = gr.File(
    #                     label="Upload Document",
    #                     file_types=[".pdf", ".docx", ".html"],
    #                     type="filepath"
    #                 )
    #                 url_input_qa = gr.Textbox(
    #                     label="Or Enter URL",
    #                     placeholder="https://example.com/document"
    #                 )
    #                 process_button_qa = gr.Button(
    #                     "Process Document",
    #                     variant="primary",
    #                     elem_classes="nvidia-button"
    #                 )
    #                 status_output_qa = gr.Textbox(
    #                     label="Processing Status",
    #                     interactive=False
    #                 )
    #                 with gr.Accordion("Markdown Output", open=False):
    #                     markdown_output_qa = gr.Markdown(
    #                         value="Markdown output will appear here..."
    #                     )
    #         with gr.Column(scale=4):
    #             gr.Markdown("### Conversation Participants")
    #             with gr.Row():
    #                 user_name = gr.Textbox(
    #                     label="User Name",
    #                     value="Chris Alexiuk",
    #                     placeholder="Enter user name",
    #                 )
    #                 user_voice = gr.Dropdown(
    #                     label="User Voice",
    #                     choices=get_voices(),
    #                     value="Chris Alexiuk",
    #                     interactive=True
    #                 )
    #             with gr.Row():
    #                 expert_name = gr.Textbox(
    #                     label="Expert Name",
    #                     value="Sven Chilton",
    #                     placeholder="Enter expert name",
    #                 )
    #                 expert_voice = gr.Dropdown(
    #                     label="Expert Voice",
    #                     choices=get_voices(),
    #                     value="Sven Chilton",
    #                     interactive=True
    #                 )

    #             with gr.Row():
    #                 qa_model_dropdown = gr.Dropdown(
    #                     choices=["DeepseekFireworks+Mistral", "GPT-4o-Azure", "Personal GPT4o", "Mistral-NV", "Deepseek+Mistral", "Mistral-OCI"],
    #                     value="DeepseekFireworks+Mistral",
    #                     scale=1,
    #                     container=False,
    #                     elem_classes="minimal-dropdown"
    #                 )
    #                 generate_qa_button = gr.Button(
    #                     "Generate Q&A",
    #                     variant="primary",
    #                     elem_classes="nvidia-button",
    #                     scale=1
    #                 )
    #                 generate_qa_audio_button = gr.Button(
    #                     "Generate Q&A Audio",
    #                     variant="primary",
    #                     elem_classes="nvidia-button",
    #                     scale=1,
    #                     interactive=False
    #                 )

    #             with gr.Column():
    #                 qa_title = gr.Markdown("### Q&A Title Will Appear Here")
    #                 qa_state = gr.State(value=None)
    #                 qa_full_audio = gr.Audio(
    #                     label="Complete Q&A Audio",
    #                     visible=False,
    #                     show_download_button=True,
    #                     elem_id="qa_audio"
    #                 )
    #                 qa_display = gr.Dataframe(
    #                     headers=["Speaker", "Utterance", "Emotion", "Audio"],
    #                     interactive=False,
    #                     wrap=True,
    #                     elem_classes="debate-table"
    #                 )

    #                 async def generate_alm_qa(model_choice, user, expert, markdown_text, u_voice, e_voice):
    #                     """Generate Q&A conversation using the API"""
    #                     try:
    #                         # Map model choice to API model name
    #                         if model_choice == "DeepseekFireworks+Mistral":
    #                             llm_model = "deepseek_fw_mistral"
    #                         elif model_choice == "GPT-4o-Azure":
    #                             llm_model = "nv_oai_gpt_4o"
    #                         elif model_choice == "Personal GPT4o":
    #                             llm_model = "personal_oai_gpt_4o"
    #                         elif model_choice == "Mistral-NV":
    #                             llm_model = "mistral_nv"
    #                         elif model_choice == "Deepseek+Mistral":
    #                             llm_model = "deepseek_mistral"
    #                         elif model_choice == "Mistral-OCI":
    #                             llm_model = "mistral_oci"
    #                         else:
    #                             llm_model = "deepseek_fw_mistral"
                            
    #                         logging.info(f"Using LLM model: {llm_model}")
                            
    #                         async with aiohttp.ClientSession() as session:
    #                             async with session.post(
    #                                 'http://a2flow-tts:8000/v1/a2tts/generate_textual_qa',
    #                                 json={
    #                                     "user_name": user,
    #                                     "user_voice": u_voice,
    #                                     "expert_name": expert,
    #                                     "expert_voice": e_voice,
    #                                     "topic_text": markdown_text,
    #                                     "llm_model": llm_model
    #                                 }
    #                             ) as response:
    #                                 if response.status == 200:
    #                                     result = await response.json()
    #                                     # Store complete QA data
    #                                     qa_data = [
    #                                         [u["speaker_name"], u["utterance"], u["emotion"]]
    #                                         for u in result["qa_list"]
    #                                     ]
    #                                     return f"### {result['qa_title']}", qa_data, result
    #                                 else:
    #                                     error_text = await response.text()
    #                                     return "### Error Generating Q&A", [[
    #                                         "Error",
    #                                         f"Failed to generate Q&A: {error_text}",
    #                                         "Error"
    #                                     ]], None
    #                     except Exception as e:
    #                         logging.error(f"Error generating Q&A: {e}")
    #                         return "### Error Generating Q&A", [[
    #                             "Error",
    #                             f"Failed to generate Q&A: {str(e)}",
    #                             "Error"
    #                         ]], None

    #                 # Connect the buttons to the mock functions
    #                 process_button_qa.click(
    #                     fn=lambda f, u: validate_inputs(f, u),
    #                     inputs=[file_input_qa, url_input_qa],
    #                     outputs=status_output_qa,
    #                 ).success(
    #                     fn=process_document,
    #                     inputs=[file_input_qa, url_input_qa],
    #                     outputs=[status_output_qa, markdown_output_qa]
    #                 )

    #                 generate_qa_button.click(
    #                     fn=generate_alm_qa,
    #                     inputs=[
    #                         qa_model_dropdown,
    #                         user_name,
    #                         expert_name,
    #                         markdown_output_qa,
    #                         user_voice,
    #                         expert_voice
    #                     ],
    #                     outputs=[
    #                         qa_title,
    #                         qa_display,
    #                         qa_state
    #                     ]
    #                 ).then(
    #                     fn=lambda: gr.update(interactive=True),
    #                     outputs=[generate_qa_audio_button]
    #                 )

    #                 # Audio generation can reuse the same function as debate
    #                 generate_qa_audio_button.click(
    #                     fn=generate_debate_audio,
    #                     inputs=[
    #                         qa_title,
    #                         qa_display,
    #                         qa_state,
    #                         model_dropdown,
    #                         gr.State(0.6),
    #                         gr.State(2.5),
    #                         gr.State(80)
    #                     ],
    #                     outputs=[qa_display, qa_full_audio]
    #                 ).then(
    #                     fn=lambda: gr.update(visible=True),
    #                     outputs=[qa_full_audio]
    #                 )



if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="NVIDIA TTS Interface")
    parser.add_argument("--port", type=int, default=7861, help="Port to run the interface on")
    parser.add_argument("--share", action="store_true", help="Create a shareable link")
    args = parser.parse_args()
    
    # Launch with the specified port and share options
    interface.launch(server_name="0.0.0.0", server_port=args.port, share=True)

# The remaining commented-out sections have been left as-is.
