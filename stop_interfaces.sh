#!/bin/bash

# Set up colors for better readability
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${YELLOW}Stopping NVIDIA TTS Interfaces...${NC}"

# Function to stop a service by its name and port
stop_service() {
    local name=$1
    local port=$2
    local pid_file="/app/logs/${name}.pid"
    
    echo "Stopping $name..."
    
    # Try to get PID from file first
    if [ -f "$pid_file" ]; then
        local pid=$(cat "$pid_file")
        if ps -p $pid > /dev/null; then
            kill $pid
            echo "$name stopped (PID: $pid)"
        else
            echo "Process with PID $pid not found, trying to find by port..."
        fi
        rm -f "$pid_file"
    else
        echo "PID file for $name not found, trying to find by port..."
    fi
    
    # Fallback to finding by port if PID file doesn't exist or process not found
    local port_pid=$(lsof -ti:$port 2>/dev/null)
    if [ -n "$port_pid" ]; then
        kill $port_pid
        echo "$name stopped (Port PID: $port_pid)"
    else
        echo "No process found running on port $port"
    fi
}

# Stop all services
stop_service "gradio" 7860
stop_service "a2flow" 7862
stop_service "easy_ar_tts" 7864
stop_service "fastapi" 8000

echo -e "${GREEN}All interfaces stopped.${NC}"

echo -e "${BLUE}Done.${NC}" 
