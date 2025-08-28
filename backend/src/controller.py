import json 
import os 
import chromadb as chroma
import chromadb.utils.embedding_functions as chr_embd
from pydantic import BaseModel
from openai import OpenAI
from chromadb import QueryResult
# ### LOCAL IMPORTS ###
from db.main import init_vectorDB
from better_profanity import profanity

class Book(BaseModel):
    title: str
    description: str


class Controller:

    def __init__(self, key:str, use_openai_embedding: bool=False):
        self.__key = key
        self.chat = OpenAI(api_key=key)
        self.openai_embd = use_openai_embedding
        self.vector_books = init_vectorDB('' if not use_openai_embedding else key)

    def __get_summary_by_title(self, title: str) -> str:
        
        with open('resource/books.json', 'r') as json_file:
            books: list[Book] = json.load(json_file)
            for book in books:
                if book['title'] == title:
                    return f"Short description of the book: {book['description']}"


    def __search_into_vector(self, question: str) -> QueryResult:
        if self.openai_embd:
            open_embd = chr_embd.OpenAIEmbeddingFunction(api_key=self.__key, model_name='text-embedding-3-small')
            quest_embd = open_embd(question)
            return self.vector_books.query(query_embeddings=quest_embd, n_results=1)
        else:
            return self.vector_books.query(query_texts=[question], n_results=1)

    def __recomand_book(self, question: str) -> str:
        res = self.__search_into_vector(question)
        book_title = res['ids'][0][0]
        input = [
            {"role": "system", "content": "You are a book recomandation system. You are allowed to display in a sentence the book name no drescription attached."},
            {"role": "user", "content": f"the book that matches the reques is this one: {book_title} the request is this: {question}\n Responde to it by recommanding the book provided with a description why it suits the situation"}
        ]

        response = self.chat.responses.create(model='gpt-4.1-nano', input=input, max_output_tokens=100)
        return response.output_text 


    def __provide_summary(self, question: str):
        res = self.__search_into_vector(question)
        book_title = res['ids'][0][0]
        input = [
            {"role": "system", "content": "You are a book recomandation system."},
            {"role": "user", "content": f"the book that matches the reques is this one: {book_title} the request is this: {question}\n Responde to it by recommanding the book provided with a description why it suits the situation"}
        ]
        tools = [
            {
                "type": "function",
                "name": "get_summary_by_title",
                "description": "Provide a short summary of the book",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"}
                    },
                    "required": ["title"],
                    "additionalProperties": False
                },
                "strict": True
            }
        ]
        response = self.chat.responses.create(model='gpt-4.1-nano', input=input, max_output_tokens=100, tools=tools)

        # reform the input using the response from the tool calling
        tool_call = response.output[0]
        args = json.loads(tool_call.arguments)
        summary = self.__get_summary_by_title(args['title'])
        input.append(tool_call)
        input.append({
            "type": "function_call_output",
            "call_id": tool_call.call_id,
            "output": summary
        })
        return self.chat.responses.create(model="gpt-4.1-nano", input=input, tools=tools).output_text



    # PUBLIC METHODS 
    def recommandation(self, question: str) -> str:
        if profanity.contains_profanity(question):
            return "A message that contains bad words won't be taken into consideration!"
        return f"{self.__recomand_book(question)}\n{self.__provide_summary(question)}"