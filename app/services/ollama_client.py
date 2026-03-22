import requests
import json
from typing import Dict, Any, List

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:latest"

def call_ollama_chat(messages: List[Dict[str, str]], json_format: bool = True) -> Any:
    """
    Calls the local Ollama LLM using the /api/chat endpoint.
    Expects messages in the format: [{"role": "user", "content": "..."}]
    """
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False
    }
    
    if json_format:
        payload["format"] = "json"

    try:
        response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=60)
        response.raise_for_status()
        
        result_data = response.json()
        content = result_data.get("message", {}).get("content", "")
        
        if json_format:
            try:
                return json.loads(content)
            except json.JSONDecodeError as e:
                print(f"JSON Parse Error from Ollama: {e}")
                print(f"Raw Content: {content}")
                return {}
                
        return content

    except Exception as e:
        print(f"Error calling local LLM Chat API: {e}")
        return {} if json_format else ""
