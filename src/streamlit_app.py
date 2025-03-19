import streamlit as st

from lora_code_writer_flow.main import LoraCodeFlow


def main():
    st.title("Coding AI Assistant")
    st.warning("Coding Assistant uses the LORA model that was fine tuned.")
    init_message = "Hello! I'm your AI coding assistant."
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.messages.append({"role": "assistant", "content": init_message})

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Say something"):
        with st.chat_message("user"):
            st.markdown(prompt)
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            with st.spinner("Thinking..."):
                response = LoraCodeFlow().kickoff({"docstring": prompt})
            with st.chat_message("assistant"):
                st.markdown(response)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
        except Exception as e:
            st.error(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
