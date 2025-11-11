#!/usr/bin/env python3
"""
Script to extract actor data from MongoDB and export to JSON format.
This script pulls all audio entries for a specific actor and exports emotion and transcript data.
"""

import os
import sys
import json
from datetime import datetime
from pymongo import MongoClient
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)

# =============================================================================
# CONFIGURATION - CHANGE THESE VALUES
# =============================================================================

# Actor name to extract data for
ACTOR_NAME = "Chris Alexiuk"

# Output JSON file path
OUTPUT_FILE = f"{ACTOR_NAME.replace(' ', '_').lower()}_emotions.json"

# MongoDB connection details (same as import script)
MONGO_CONFIG = {
    "host": os.environ.get("ACTOR_MONGO_HOST", "mongodb.flashlit.ai"),
    "port": os.environ.get("ACTOR_MONGO_PORT", "27017"),
    "username": os.environ.get("ACTOR_MONGO_USER", "admin"),
    "password": os.environ.get("ACTOR_MONGO_PASS", "secret"),
    "database": os.environ.get("ACTOR_MONGO_DB", "audio_sources_db"),
    "collection": os.environ.get("ACTOR_MONGO_COLLECTION", "audio_prompts_a2flow")
}

# =============================================================================
# SCRIPT FUNCTIONS
# =============================================================================

def connect_to_mongodb():
    """Connect to MongoDB and return database and collection"""
    try:
        # Create MongoDB connection string
        mongo_uri = f"mongodb://{MONGO_CONFIG['username']}:{MONGO_CONFIG['password']}@{MONGO_CONFIG['host']}:{MONGO_CONFIG['port']}/"
        
        # Connect to MongoDB
        client = MongoClient(mongo_uri)
        db = client[MONGO_CONFIG['database']]
        collection = db[MONGO_CONFIG['collection']]
        
        # Test the connection
        client.server_info()
        logging.info("✅ Successfully connected to MongoDB")
        return db, collection
    except Exception as e:
        logging.error(f"❌ Failed to connect to MongoDB: {str(e)}")
        return None, None

def extract_actor_data(collection, actor_name):
    """Extract all data for a specific actor"""
    try:
        # Find all documents for this actor
        cursor = collection.find({"actor_name": actor_name})
        
        # Convert to list and count
        documents = list(cursor)
        logging.info(f"Found {len(documents)} entries for actor '{actor_name}'")
        
        if not documents:
            logging.warning(f"No entries found for actor '{actor_name}'")
            return []
        
        # Extract relevant data
        actor_data = []
        for doc in documents:
            entry = {
                "emotion": doc.get("emotion", "Unknown"),
                "transcription": doc.get("transcription", ""),
                "language_code": doc.get("language_code", "en-US"),
                "original_filename": doc.get("original_filename", ""),
                "created_at": doc.get("created_at", "").isoformat() if doc.get("created_at") else "",
                "document_id": str(doc.get("_id", ""))
            }
            actor_data.append(entry)
        
        # Sort by emotion for better organization
        actor_data.sort(key=lambda x: x["emotion"])
        
        return actor_data
        
    except Exception as e:
        logging.error(f"Error extracting actor data: {e}")
        return []

def save_to_json(data, output_file, actor_name):
    """Save data to JSON file"""
    try:
        # Create the output structure
        output_data = {
            "actor_name": actor_name,
            "total_emotions": len(data),
            "extracted_at": datetime.now().isoformat(),
            "database": MONGO_CONFIG['database'],
            "collection": MONGO_CONFIG['collection'],
            "emotions": data
        }
        
        # Save to JSON file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        logging.info(f"✅ Data saved to {output_file}")
        return True
        
    except Exception as e:
        logging.error(f"Error saving to JSON: {e}")
        return False

def display_summary(data, actor_name):
    """Display a summary of the extracted data"""
    if not data:
        print(f"\n❌ No data found for actor '{actor_name}'")
        return
    
    print(f"\n📊 EXTRACTION SUMMARY")
    print("=" * 50)
    print(f"🎭 Actor: {actor_name}")
    print(f"📈 Total emotions: {len(data)}")
    print(f"🗂️  Database: {MONGO_CONFIG['database']}")
    print(f"📁 Collection: {MONGO_CONFIG['collection']}")
    
    # Show emotions list
    emotions = [entry["emotion"] for entry in data]
    print(f"\n🎨 Emotions found:")
    for i, emotion in enumerate(emotions, 1):
        print(f"   {i:2d}. {emotion}")
    
    # Show sample transcriptions
    print(f"\n📝 Sample transcriptions:")
    for i, entry in enumerate(data[:3], 1):
        transcript = entry["transcription"][:60] + "..." if len(entry["transcription"]) > 60 else entry["transcription"]
        print(f"   {i}. [{entry['emotion']}] {transcript}")
    
    if len(data) > 3:
        print(f"   ... and {len(data) - 3} more entries")

def main():
    """Main function"""
    print("🎭 NVIDIA Actor Data Extractor")
    print("=" * 50)
    
    print(f"🔍 Extracting data for actor: {ACTOR_NAME}")
    print(f"📄 Output file: {OUTPUT_FILE}")
    
    # Connect to MongoDB
    print("\n🔗 Connecting to MongoDB...")
    db, collection = connect_to_mongodb()
    if db is None or collection is None:
        print("❌ Failed to connect to database")
        return False
    
    # Extract actor data
    print(f"\n🔍 Searching for '{ACTOR_NAME}' entries...")
    actor_data = extract_actor_data(collection, ACTOR_NAME)
    
    if not actor_data:
        print(f"❌ No data found for actor '{ACTOR_NAME}'")
        print("💡 Make sure the actor name is spelled correctly")
        return False
    
    # Save to JSON
    print(f"\n💾 Saving data to {OUTPUT_FILE}...")
    if save_to_json(actor_data, OUTPUT_FILE, ACTOR_NAME):
        print("✅ Data exported successfully!")
    else:
        print("❌ Failed to save data")
        return False
    
    # Display summary
    display_summary(actor_data, ACTOR_NAME)
    
    print(f"\n🎉 Export completed successfully!")
    print(f"📁 JSON file saved as: {OUTPUT_FILE}")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if success:
            sys.exit(0)
        else:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Export cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        sys.exit(1) 