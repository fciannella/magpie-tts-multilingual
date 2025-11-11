#!/bin/bash

# Set up colors for better readability
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

# Source the .env file
if [ -f .env ]; then
    echo -e "${BLUE}Loading environment variables from .env file${NC}"
    set -o allexport
    source .env
    set +o allexport
else
    echo -e "${RED}Warning: .env file not found${NC}"
fi

echo -e "${GREEN}Starting NVIDIA TTS Interfaces${NC}"
echo -e "${YELLOW}Press Ctrl+C to stop all interfaces${NC}"
echo

# Create logs directory if it doesn't exist
mkdir -p /app/logs
mkdir -p /app/audio_files

# Default values for environment variables if not set
: "${ENABLE_GRADIO:=true}"  # Enable Magpie interface by default
: "${ENABLE_FASTAPI:=true}"  # Enable FastAPI interface by default
: "${GRADIO_PORT:=7860}"
: "${FASTAPI_PORT:=8020}"

# Function to check if a port is in use
port_in_use() {
    lsof -i:"$1" >/dev/null 2>&1
    return $?
}

# Function to start the interface and store its PID
start_interface() {
    local name=$1
    local cmd=$2
    local port=$3
    local log_file="/app/logs/${name}.log"
    
    # Check if port is already in use
    if port_in_use "$port"; then
        echo -e "${RED}Port $port is already in use. Cannot start $name.${NC}"
        return 1
    fi
    
    # Start the interface
    echo -e "${BLUE}Starting $name on port $port...${NC}"
    nohup $cmd > "$log_file" 2>&1 &
    local pid=$!
    
    # Store the PID in a file for later cleanup
    echo $pid > "/app/logs/${name}.pid"
    
    # Wait a bit to ensure it started properly
    sleep 2
    
    # Check if the process is still running
    if ps -p $pid > /dev/null; then
        echo -e "${GREEN}$name started successfully with PID $pid${NC}"
        echo -e "${PURPLE}Logs available at $log_file${NC}"
        return 0
    else
        echo -e "${RED}$name failed to start. Check logs at $log_file${NC}"
        return 1
    fi
}

# Set up trap to handle SIGINT (Ctrl+C) and SIGTERM
trap cleanup SIGINT SIGTERM

# Function to clean up processes on exit
cleanup() {
    echo -e "${YELLOW}Stopping all interfaces...${NC}"
    /app/stop_interfaces.sh
    exit 0
}

# Initialize counter for started interfaces
STARTED_COUNT=0

# Start Magpie/Multilingual TTS Gradio interface
if [ "${ENABLE_GRADIO}" = "true" ]; then
    echo -e "${GREEN}===========================================${NC}"
    echo -e "${GREEN}  Starting Magpie TTS Interface${NC}"
    echo -e "${GREEN}===========================================${NC}"
    echo ""
    
    start_interface "gradio" "gradio /app/gradio_interface.py --demo-name=interface" ${GRADIO_PORT}
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Magpie TTS Interface is running${NC}"
        echo -e "${BLUE}  → Web UI: http://localhost:${GRADIO_PORT}${NC}"
        echo -e "${BLUE}  → Logs: /app/logs/gradio.log${NC}"
        echo ""
        ((STARTED_COUNT++))
    else
        echo -e "${RED}Failed to start Magpie interface. Check logs at /app/logs/gradio.log${NC}"
    fi
else
    echo -e "${YELLOW}Skipping Magpie interface (ENABLE_GRADIO=false)${NC}"
fi

# Start FastAPI interface
if [ "${ENABLE_FASTAPI}" = "true" ]; then
    echo -e "${GREEN}===========================================${NC}"
    echo -e "${GREEN}  Starting FastAPI Interface${NC}"
    echo -e "${GREEN}===========================================${NC}"
    echo ""
    
    start_interface "fastapi" "python /app/fastapi_interface.py --port ${FASTAPI_PORT}" ${FASTAPI_PORT}
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ FastAPI Interface is running${NC}"
        echo -e "${BLUE}  → API: http://localhost:${FASTAPI_PORT}${NC}"
        echo -e "${BLUE}  → Docs: http://localhost:${FASTAPI_PORT}/docs${NC}"
        echo -e "${BLUE}  → Logs: /app/logs/fastapi.log${NC}"
        echo ""
        ((STARTED_COUNT++))
    else
        echo -e "${RED}Failed to start FastAPI interface. Check logs at /app/logs/fastapi.log${NC}"
    fi
else
    echo -e "${YELLOW}Skipping FastAPI interface (ENABLE_FASTAPI=false)${NC}"
fi

# Check if any interfaces were started
if [ $STARTED_COUNT -eq 0 ]; then
    echo -e "${RED}No interfaces were started. Please enable at least one interface:${NC}"
    echo -e "${YELLOW}  ENABLE_GRADIO=true${NC}"
    echo -e "${YELLOW}  ENABLE_FASTAPI=true${NC}"
    exit 1
else
    echo -e "${GREEN}===========================================${NC}"
    echo -e "${GREEN}  All Interfaces Started Successfully${NC}"
    echo -e "${GREEN}===========================================${NC}"
    echo ""
    echo -e "${GREEN}Started $STARTED_COUNT interface(s)${NC}"
    echo -e "${YELLOW}Press Ctrl+C to stop all interfaces${NC}"
    echo ""
    
    # Keep the script running
    while true; do
        sleep 1
    done
fi 
