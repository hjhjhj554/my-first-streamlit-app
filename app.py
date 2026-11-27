import streamlit as st

st.title("My First Mac App")
st.write("Hello! Streamlit is working.")
name = st.text_input("What is your name?")
if name:
    st.success(f"Welcome, {name}!")
