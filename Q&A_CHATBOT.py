from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers.string import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st
import os

prompt = ChatPromptTemplate.from_messages([
    ("system", "Hey, you are a helpful assistant. Please respond to the user queries."),
    ("user", "{question}")
])
model = Ollama(model="gemma3:1b")
output_parser = StrOutputParser()

# Example function to generate a response
def generate_response(user_input):
    chain = prompt | model | output_parser
    return chain.invoke({"question": user_input})


if __name__ == "__main__":
    st.title("Q&A Chatbot with Ollama and Open Source Models")
    user_input = st.text_input("Enter your question:")
    if user_input:
        response = generate_response(user_input)
        st.write(response)