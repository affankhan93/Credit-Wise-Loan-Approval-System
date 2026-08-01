from dotenv import load_dotenv
import bcrypt
import os
from supabase import create_client, Client
import streamlit as st

load_dotenv() 

@st.cache_resource()
def get_supabase_client() -> Client:
    # get my supabase url and key from environment variables (.env file)
    url = os.getenv("SUPABASE_URL") 
    key = os.getenv("SUPABASE_KEY")
    return create_client(url, key)

supabase_client = get_supabase_client()

def hash_password(password: str) -> str:
    # Hash a password using bcrypt.
    hased = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    return hased.decode('utf-8')

def verify_password(password: str, hashed_password: str) -> bool:
    # Verify a password against a hashed password."
    return bcrypt.checkpw(password.encode('utf-8'), hashed_password.encode('utf-8'))

def sign_up(username: str, password: str) -> tuple[bool, str]:
    # Sign up a new user. Returns a tuple of (success, message)."
    if not username or not password:
        return False, "Username and password cannot be empty."

    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    # Check if the username already exists in the database
    existing_user = supabase_client.table("users").select("*").eq("username", username).execute()
    if existing_user.data:
        return False, "Username already exists."

    hashed_password = hash_password(password)

    try:
        supabase_client.table('users').insert({
            "username": username,
            "password_hash": hashed_password
        }).execute()
        return True, "User registered successfully."
    except Exception as e:
        return False, f"Error registering user: {str(e)}" 
    

def sign_in(username: str, password: str) -> tuple[bool, str]:
    # Veify user credentials and sign in. Returns a tuple of (success, message).
    if not username or not password:
        return False, "Username and password cannot be empty."

    result = supabase_client.table("users").select("username, password_hash").eq("username", username).execute()

    if not result.data:
        return False, "Invalid username or password."

    stored_hashed_password = result.data[0]["password_hash"]

    if verify_password(password, stored_hashed_password):
        return True, "Login successful."
    else:
        return False, "Invalid username or password."

def login_page():
    # Renders the login/signup page using Streamlit. Returns True if user is authenticated, False otherwise.

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "username" not in st.session_state:
        st.session_state.username = None 

    if st.session_state.authenticated:
        return True 

    st.markdown("## Credit Wise Login Approval System")

    tab1, tab2 = st.tabs(["Sign In", "Sign Up"]) 

    with tab1:
        with st.form("sign_in_form"):
            username = st.text_input("Username", key="sign_in_username")
            password = st.text_input("Password", type="password", key='sign_in_password')
            submit_button = st.form_submit_button("Sign In")

            if submit_button:
                success, message = sign_in(username, password)
                if success:
                    st.session_state.authenticated = True 
                    st.session_state.username = username 
                    st.success(message) 
                    st.rerun()
                else:
                    st.error(message)

    with tab2: 
        with st.form("sign_up_form"):
            new_username = st.text_input("Username", key="sign_up_username")
            new_password = st.text_input("Password", type="password", key='sign_up_password')
            confirm_password = st.text_input("Confirm Password", type="password", key='confirm_password')
            submit_button = st.form_submit_button("Sign Up")

            if submit_button:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    success, message = sign_up(new_username, new_password)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
    return False



            





