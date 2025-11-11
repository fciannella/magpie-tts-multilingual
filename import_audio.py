import os
import base64
import requests
import json
import time
import hashlib
from pydub import AudioSegment
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
import logging

# Configure logging with DEBUG level
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(message)s'
)

# Get MongoDB connection details from environment variables
mongo_host = os.environ.get("ACTOR_MONGO_HOST", "localhost")
mongo_port = os.environ.get("ACTOR_MONGO_PORT", "27017")
mongo_user = os.environ.get("ACTOR_MONGO_USER", "admin")
mongo_pass = os.environ.get("ACTOR_MONGO_PASS", "secret")

# Create MongoDB connection string
mongo_uri = f"mongodb://{mongo_user}:{mongo_pass}@{mongo_host}:{mongo_port}/"

try:
    # Connect to MongoDB
    client = MongoClient(mongo_uri)
    db = client[os.environ.get("ACTOR_MONGO_DB", "audio_sources_db")]
    collection_name = os.environ.get("ACTOR_MONGO_COLLECTION", "audio_prompts_a2flow")
    
    # Test the connection
    client.server_info()
    logging.info("Successfully connected to MongoDB")
except Exception as e:
    logging.error(f"Failed to connect to MongoDB: {str(e)}")
    raise

# Helper function to convert audio to WAV format if not already
# def convert_to_wav(input_file_path):
#     # Check if the input file is already a WAV file
#     if input_file_path.lower().endswith(".wav"):
#         return input_file_path
#
#     # Convert to WAV
#     audio = AudioSegment.from_file(input_file_path)
#     wav_file_path = os.path.splitext(input_file_path)[0] + ".wav"
#     audio.export(wav_file_path, format="wav")
#     return wav_file_path


def convert_to_wav(input_file_path):

    if input_file_path.lower().endswith(".wav"):
        # Load the WAV file to ensure it has only one channel
        audio = AudioSegment.from_wav(input_file_path)
    else:
        # Convert other formats to WAV
        audio = AudioSegment.from_file(input_file_path)

    # Ensure the audio is mono (one channel)
    audio = audio.set_channels(1)

    # Define the path for the resampled file with "_resampled" suffix
    resampled_file_path = os.path.splitext(input_file_path)[0] + "_resampled.wav"

    # Export the resampled audio as a 16-bit PCM WAV file
    audio.export(resampled_file_path, format="wav", parameters=["-acodec", "pcm_s16le"])

    # Define the output WAV file path
    # wav_file_path = os.path.splitext(input_file_path)[0] + "_mono.wav"

    # Export the audio as a mono WAV file
    audio.export(resampled_file_path, format="wav")
    return resampled_file_path


# Function to transcribe audio using the local transcription service
def transcribe_audio(file_path):
    url = "http://riva-stub-service:8000/v1/speech_recognition/transcribe"
    files = {"file": open(file_path, "rb")}
    data = {"language_code": "en-US", "enable_diarization": "false"}

    response = requests.post(url, files=files, data=data)
    response.raise_for_status()
    return response.json()  # Assumes JSON response with transcription


# Function to encode audio file to base64
def encode_audio_to_base64(file_path):
    with open(file_path, "rb") as audio_file:
        return base64.b64encode(audio_file.read()).decode("utf-8")


# Main function to process, transcribe, and save data to MongoDB
def process_and_store_audio(audio_file_path, actor_name, emotion, audio_document):
    try:
        # Read and process the audio file
        with open(audio_file_path, 'rb') as audio_file:
            audio_bytes = audio_file.read()
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')

        # Add audio base64 to the document
        audio_document['audio_base64'] = audio_base64
        logging.debug(f"Saving document with transcript: {audio_document.get('transcription', 'None')}")

        # Insert into MongoDB
        result = db[collection_name].insert_one(audio_document)
        
        return f"Voice saved successfully for actor {actor_name}", True

    except Exception as e:
        logging.error(f"Error processing audio: {e}")
        return str(e), False


def get_unique_emotions_for_actor(actor_name):
    collection = db[collection_name]

    pipeline = [
        {"$match": {"actor_name": actor_name}},
        {"$group": {"_id": None, "unique_emotions": {"$addToSet": "$emotion"}}}
    ]
    result = list(collection.aggregate(pipeline))
    if result:
        unique_emotions = result[0]["unique_emotions"]
    else:
        unique_emotions = []
    return unique_emotions


def get_audio_base64_by_id(document_id):
    collection = db[collection_name]
    # Fetch the document with the specified _id and retrieve its audio_base64
    document = collection.find_one({"_id": document_id})
    if document:
        return document.get("audio_base64", "")
    return ""  # Return empty if the document or audio_base64 field is not found


def create_documents_for_unique_emotions(actor_name, new_actor_name, transcription):
    collection = db[collection_name]
    # Get unique emotions for the specified actor
    unique_emotions = get_unique_emotions_for_actor(actor_name)

    audio_base64 = get_audio_base64_by_id("25dccc4b3d1c0a0b00cf852800e45d75")
    # Prepare new documents for each unique emotion
    new_documents = []
    for emotion in unique_emotions:
        _id = _id = hashlib.md5((emotion + transcription).encode("utf-8")).hexdigest()
        new_doc = {
            "_id": _id,
            "original_filename": emotion+".wav",
            "actor_name": new_actor_name,
            "language_code": "en-US",
            "transcription": transcription,
            "emotion": emotion,
            "audio_base64": audio_base64  # Leave empty as specified
        }
        new_documents.append(new_doc)

    # Insert new documents into the collection
    if new_documents:
        collection.insert_many(new_documents)
        print(f"Inserted {len(new_documents)} documents for actor {new_actor_name} with unique emotions.")
    else:
        print("No unique emotions found to create new documents.")


# Helper function to import a single audio file for a new actor
def import_single_audio(audio_file_path, actor_name, emotion, transcription=""):
    """
    Import a single audio file for a new actor
    
    Args:
        audio_file_path (str): Path to the audio file
        actor_name (str): Name of the actor/voice
        emotion (str): Emotion label (e.g., "happy", "sad", "angry")
        transcription (str): Optional transcription of the audio
    
    Returns:
        tuple: (success_message, success_boolean)
    """
    try:
        # Convert to WAV format if needed
        wav_file_path = convert_to_wav(audio_file_path)
        
        # Create document structure
        audio_document = {
            "original_filename": os.path.basename(audio_file_path),
            "actor_name": actor_name,
            "language_code": "en-US",
            "transcription": transcription,
            "emotion": emotion,
            "created_at": datetime.now()
        }
        
        # Process and store
        result_message, success = process_and_store_audio(wav_file_path, actor_name, emotion, audio_document)
        
        # Clean up temporary file if it was created
        if wav_file_path != audio_file_path and os.path.exists(wav_file_path):
            os.remove(wav_file_path)
            
        return result_message, success
        
    except Exception as e:
        logging.error(f"Error importing single audio: {e}")
        return f"Error importing audio: {str(e)}", False


# Helper function to import multiple files for a new actor
def import_actor_emotions(source_directory, actor_name, file_emotion_map=None):
    """
    Import multiple audio files for a new actor
    
    Args:
        source_directory (str): Directory containing audio files
        actor_name (str): Name of the actor/voice
        file_emotion_map (dict): Optional mapping of filename to emotion
                                If None, uses filename as emotion
    
    Returns:
        dict: Results of each import
    """
    results = {}
    
    if not os.path.exists(source_directory):
        logging.error(f"Source directory does not exist: {source_directory}")
        return {"error": "Source directory not found"}
    
    for filename in os.listdir(source_directory):
        if not filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac')):
            continue
            
        file_path = os.path.join(source_directory, filename)
        
        # Determine emotion from filename or mapping
        if file_emotion_map and filename in file_emotion_map:
            emotion = file_emotion_map[filename]
        else:
            emotion = os.path.splitext(filename)[0]
        
        logging.info(f"Processing {filename} with emotion: {emotion}")
        
        # Import the file
        message, success = import_single_audio(file_path, actor_name, emotion)
        results[filename] = {"success": success, "message": message}
        
        if success:
            logging.info(f"Successfully imported {filename}")
        else:
            logging.error(f"Failed to import {filename}: {message}")
    
    return results


# Helper function to create multiple emotion entries using the same audio file
def import_actor_all_emotions(audio_file_path, actor_name, transcription, emotions_list=None):
    """
    Import a single audio file for a new actor and create entries for all emotions
    using the same audio file and transcription
    
    Args:
        audio_file_path (str): Path to the audio file
        actor_name (str): Name of the actor/voice
        transcription (str): Transcription of the audio
        emotions_list (list): List of emotions to create. If None, uses default emotions.
    
    Returns:
        dict: Results of each emotion import
    """
    # Default emotions list if none provided
    if emotions_list is None:
        emotions_list = [
            "Joy", "Sadness", "Anger", "Fear", "Surprise", "Disgust", 
            "LoveAffection", "Pride", "Contempt", "Curiosity", "Sarcasm", 
            "Excitement", "Determination", "Suspense", "Confusion", "Confidence", 
            "Frustration", "Politeness", "Authority", "Playfulness", "Questioning", 
            "Statement", "Shouted", "Exclamation", "Narrative", "Instructional", 
            "Persuasive", "Reassuring", "Reflective", "Sigh", "GiggleChuckle", 
            "Gasp", "Groan", "Clear", "Whiny"
        ]
    
    results = {}
    
    try:
        # Convert to WAV format if needed
        wav_file_path = convert_to_wav(audio_file_path)
        
        # Read and encode audio once
        with open(wav_file_path, 'rb') as audio_file:
            audio_bytes = audio_file.read()
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        logging.info(f"Processing audio for actor '{actor_name}' with {len(emotions_list)} emotions")
        
        # Create a document for each emotion
        for emotion in emotions_list:
            try:
                # Create document structure
                audio_document = {
                    "original_filename": os.path.basename(audio_file_path),
                    "actor_name": actor_name,
                    "language_code": "en-US",
                    "transcription": transcription,
                    "emotion": emotion,
                    "audio_base64": audio_base64,
                    "created_at": datetime.now()
                }
                
                # Insert into MongoDB
                result = db[collection_name].insert_one(audio_document)
                
                results[emotion] = {
                    "success": True, 
                    "message": f"Successfully created {emotion} entry",
                    "document_id": str(result.inserted_id)
                }
                
                logging.info(f"Created entry for emotion '{emotion}' with ID: {result.inserted_id}")
                
            except Exception as e:
                results[emotion] = {
                    "success": False, 
                    "message": f"Failed to create {emotion} entry: {str(e)}"
                }
                logging.error(f"Error creating entry for emotion '{emotion}': {e}")
        
        # Clean up temporary file if it was created
        if wav_file_path != audio_file_path and os.path.exists(wav_file_path):
            os.remove(wav_file_path)
        
        # Summary
        successful_count = sum(1 for r in results.values() if r["success"])
        logging.info(f"Successfully created {successful_count}/{len(emotions_list)} emotion entries for actor '{actor_name}'")
        
        return results
        
    except Exception as e:
        logging.error(f"Error importing actor emotions: {e}")
        return {"error": f"Failed to process audio: {str(e)}"}


# Helper function to create emotion entries using a custom emotions list
def import_actor_custom_emotions(audio_file_path, actor_name, transcription, custom_emotions):
    """
    Import a single audio file for a new actor with custom emotion list
    
    Args:
        audio_file_path (str): Path to the audio file
        actor_name (str): Name of the actor/voice
        transcription (str): Transcription of the audio
        custom_emotions (list): Custom list of emotions to create
    
    Returns:
        dict: Results of each emotion import
    """
    return import_actor_all_emotions(audio_file_path, actor_name, transcription, custom_emotions)


# Example usage
if __name__ == "__main__":
    
    # Example 1: Import a single audio file
    # message, success = import_single_audio(
    #     audio_file_path="/path/to/your/audio.wav",
    #     actor_name="Your Actor Name",
    #     emotion="happy",
    #     transcription="Hello, how are you today?"
    # )
    # print(f"Import result: {message}")
    
    # Example 2: Import multiple files from a directory
    # results = import_actor_emotions(
    #     source_directory="/path/to/audio/files",
    #     actor_name="Your Actor Name"
    # )
    # for filename, result in results.items():
    #     print(f"{filename}: {result['message']}")
    
    # Example 3: Import with custom emotion mapping
    # emotion_map = {
    #     "recording1.wav": "happy",
    #     "recording2.wav": "sad", 
    #     "recording3.wav": "angry"
    # }
    # results = import_actor_emotions(
    #     source_directory="/path/to/audio/files",
    #     actor_name="Your Actor Name",
    #     file_emotion_map=emotion_map
    # )
    
    # Example 4: Create ALL emotions using ONE audio file (NEW!)
    # results = import_actor_all_emotions(
    #     audio_file_path="/path/to/neutral_voice.wav",
    #     actor_name="Your Actor Name",
    #     transcription="Hello, this is a sample voice recording"
    # )
    # successful_count = sum(1 for r in results.values() if r.get("success", False))
    # print(f"Created {successful_count} emotion entries")
    
    # Example 5: Create CUSTOM emotions using ONE audio file
    # custom_emotions = ["happy", "sad", "angry", "excited", "calm"]
    # results = import_actor_custom_emotions(
    #     audio_file_path="/path/to/neutral_voice.wav",
    #     actor_name="Your Actor Name", 
    #     transcription="Hello, this is a sample voice recording",
    #     custom_emotions=custom_emotions
    # )
    
    # Original batch processing (uncomment to use)
    source_dir = "/chris_recordinds"
    actor_name = "Chris Alexiuk"
    for filename in os.listdir(source_dir):
        print(f"Processing File {filename}")
        input_audio_path = os.path.join(source_dir, filename)

        # Extract the emotion from the filename (remove the extension)
        emotion = os.path.splitext(filename)[0]

        # Call the process_and_store_audio function
        process_and_store_audio(input_audio_path, actor_name, emotion)
        print(f"Processed '{filename}' with emotion '{emotion}'.")
        time.sleep(1)

# Example usage
# if __name__ == "__main__":
#     actor_name = "Sven Chilton"
#     transcription = "I look around the world, and all I see is human suffering"
#     new_actor_name = "Woody Allen"
#
#     create_documents_for_unique_emotions(actor_name, new_actor_name, transcription)
