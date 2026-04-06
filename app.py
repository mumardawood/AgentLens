"""Streamlit UI for AgentLens."""

import streamlit as st
from agent_core import create_agent
from config import (
    APP_TITLE,
    APP_ICON,
    AVAILABLE_OPENAI_MODELS,
    AVAILABLE_OLLAMA_MODELS
)
from ollama_utils import check_ollama_connection, list_models


def init_session_state():
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "provider" not in st.session_state:
        st.session_state.provider = "openai"


def main():
    """Main application entry point."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="centered"
    )

    init_session_state()

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.markdown("AI Agent with OpenAI and Ollama support")

    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")

        provider = st.selectbox(
            "Select Provider",
            ["openai", "ollama"],
            index=0 if st.session_state.provider == "openai" else 1
        )

        if provider != st.session_state.provider:
            st.session_state.provider = provider
            st.session_state.agent = None

        if provider == "openai":
            model = st.selectbox("Select Model", AVAILABLE_OPENAI_MODELS)
        else:
            # Check Ollama connection
            if check_ollama_connection():
                ollama_models = list_models()
                if ollama_models:
                    model_names = [m.get("name", "unknown") for m in ollama_models]
                    model = st.selectbox("Select Model", model_names)
                else:
                    model = st.selectbox("Select Model", AVAILABLE_OLLAMA_MODELS)
            else:
                st.error("Ollama not connected at http://localhost:11434")
                st.info("Install Ollama and run: ollama serve")
                model = None

        temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
        max_tokens = st.slider("Max Tokens", 100, 2000, 500)

    # Initialize agent
    if st.session_state.agent is None:
        try:
            st.session_state.agent = create_agent(provider)
        except ValueError as e:
            st.error(str(e))

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response
        if st.session_state.agent and model:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.agent.chat(
                        message=prompt,
                        model=model if model else None,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
                    st.markdown(response)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response}
                    )
        else:
            st.error("Please configure the agent properly in the sidebar.")

    # Clear chat button
    if st.sidebar.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


if __name__ == "__main__":
    main()