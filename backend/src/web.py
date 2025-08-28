import streamlit as st
import time
import os
from controller import Controller
from langchain_openai.chat_models import ChatOpenAI
from better_profanity import profanity


class App:

    # define the page state_variables
    def __init__(self):
        self.init = False
        self.OPENAP_KEY: str = os.getenv('OPENAI_API_KEY')
        self.prompt: str
        self.controller: Controller

    def __markdown_msg(self, text: str):
        with st.chat_message('ai'):
            st.markdown(text)
            st.session_state.history.append({"role": "ai", "text": text})

    def page_layout(self):
        st.title("📚 Online Library")
        self.prompt = st.chat_input("Whatever book you like...")

        # set a state for the historicity
        if "history" not in st.session_state:
            st.session_state.history = []

        
        # INITIAL MESSAGE FROM CHAT
        def gen_text(text: str):
            for word in text:
                yield word 
                time.sleep(0.01)
        if not self.init:
            with st.chat_message('ai'):
                msg = 'Wellcome to your online library! What can I do for you'
                st.write_stream(gen_text(msg))
                st.session_state.history.append({"role": "ai", "text": f"{msg}"})
            self.init = True


    def run(self, openai_embedding: bool=False):
        if self.OPENAP_KEY and self.prompt:

            # set the message from the user
            with st.chat_message('user'):
                st.markdown(profanity.censor(self.prompt))
                st.session_state.history.append({"role": "user", "text": profanity.censor(self.prompt)})

            self.controller = Controller(self.OPENAP_KEY, openai_embedding)
            self.__markdown_msg(f"{self.controller.recommandation(self.prompt)}")
            
        
        

    
    