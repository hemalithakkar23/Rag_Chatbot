import streamlit as st
import json
import hashlib
from streamlit_option_menu import option_menu
from rag_core import get_rag_chain, get_vector_store
from rag_core import get_rag_chain, get_vector_store

# --- Configuration & Helpers ---
from config import AUTH_FILE, GOOGLE_API_KEY

def hash_password(password):
    """Hashes a password for secure storage."""
    return hashlib.sha256(password.encode()).hexdigest()

def get_users():
    """Loads user data from the authentication file."""
    if not os.path.exists(AUTH_FILE):
        with open(AUTH_FILE, "w") as f:
            json.dump({}, f)
    with open(AUTH_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    """Saves user data to the authentication file."""
    with open(AUTH_FILE, "w") as f:
        json.dump(users, f, indent=4)

# --- Authentication Pages ---

def register_page():
    st.header("Register")
    with st.form("register_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit_button = st.form_submit_button("Register")
    
    if submit_button:
        users = get_users()
        if username in users:
            st.error("Username already exists!")
        else:
            users[username] = hash_password(password)
            save_users(users)
            st.success("Registration successful! Please log in.")
            st.session_state["page"] = "Login"
            st.rerun()

def login_page():
    st.header("Login")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit_button = st.form_submit_button("Login")
    
    if submit_button:
        users = get_users()
        if username in users and users[username] == hash_password(password):
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            st.success(f"Welcome, {username}!")
            st.session_state["page"] = "Chat"
            st.rerun()
        else:
            st.error("Invalid username or password.")

# --- RAG Chatbot Page ---

def chatbot_page():
    st.title(f"RAG Document QA Chatbot")
    
    # Logout button
    if st.button("Logout"):
        del st.session_state["authenticated"]
        del st.session_state["username"]
        del st.session_state["page"]
        st.rerun()

    # File uploader
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle file upload and RAG training
    if uploaded_file and "vector_store" not in st.session_state:
        with st.spinner("Processing document... This may take a moment."):
            try:
                # Save the file to a temporary location
                with open(f"./data/{uploaded_file.name}", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Create the RAG chain and vector store
                vector_store = get_vector_store(f"./data/{uploaded_file.name}")
                st.session_state["vector_store"] = vector_store
                st.session_state["rag_chain"] = get_rag_chain(vector_store)
                st.success("Document processed! You can now ask questions.")
            except Exception as e:
                st.error(f"Error processing document: {e}")
                st.session_state["vector_store"] = None
                st.session_state["rag_chain"] = None
    
    # Accept user input and process RAG query
    if "rag_chain" in st.session_state and st.session_state["rag_chain"]:
        prompt = st.chat_input("Ask a question about the document:")
        if prompt:
            # Display user message in chat message container
            st.chat_message("user").markdown(prompt)
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Generate and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        # Use the RAG chain to get a response
                        response = st.session_state["rag_chain"].invoke(prompt)
                        st.markdown(response)
                        # Add assistant response to chat history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"Error generating response: {e}")
    elif uploaded_file:
        st.info("Please wait for the document to finish processing before asking a question.")
    else:
        st.info("Please upload a PDF document to start.")
        
# --- Main Application Logic ---

def main():
    st.set_page_config(page_title="RAG Document QA Chatbot", layout="wide")
    
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
        st.session_state["page"] = "Login"
    
    if st.session_state["authenticated"]:
        chatbot_page()
    else:
        with st.sidebar:
            selected_page = option_menu(
                "Menu",
                ["Login", "Register"],
                icons=["box-arrow-in-right", "person-plus"],
                menu_icon="cast",
                default_index=0
            )
        
        if selected_page == "Register":
            register_page()
        else:
            login_page()

if __name__ == "__main__":
    main()