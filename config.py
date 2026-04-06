"""Configuration and constants for AgentLens."""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("DEFAULT_OPENAI_MODEL", "gpt-4o-mini")

# Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("DEFAULT_OLLAMA_MODEL", "llama3.2")

# Application Settings
APP_TITLE = "AgentLens"
APP_ICON = "🔍"

# Model Options
AVAILABLE_OLLAMA_MODELS = ["llama3.2", "mistral", "qwen2.5"]
AVAILABLE_OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"]

# System prompts
SYSTEM_PROMPT = """You are a helpful AI assistant. Provide clear, accurate, and concise responses."""