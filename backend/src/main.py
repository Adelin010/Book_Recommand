from openai import OpenAI
import os 
from pydantic import BaseModel
from pprint import pprint
import chromadb.utils.embedding_functions as embd_funcs
from chromadb import QueryResult
import json

# local imports
from db.main import init_vectorDB

API_KEY = os.getenv('OPENAI_API_KEY')
chat = OpenAI(api_key=API_KEY)

# --------------------------------------------
# 1. Defining the class types for the app
# --------------------------------------------

class Book(BaseModel):
    title: str
    description: str


def recom_title_book(question: str, openai_activate: bool=False)-> str:
    global chat 

    vector_books = init_vectorDB('' if not openai_activate else API_KEY)
    res: QueryResult
    
    if not openai_activate:  
        res = vector_books.query(query_texts=[question], n_results=1)
    else:
        open_embd = embd_funcs.OpenAIEmbeddingFunction(api_key=API_KEY, model_name='text-embedding-3-small')
        quest_embd = open_embd(question)
        res = vector_books.query(query_embeddings=quest_embd, n_results=1)

    book_title = res['ids'][0][0]

    input = [
        {"role": "system", "content": "You are a book recomandation system. You are allowed to display in a sentence the book name no drescription attached."},
        {"role": "user", "content": f"the book that matches the reques is this one: {book_title} the request is this: {question}\n Responde to it by recommanding the book provided with a description why it suits the situation"}
    ]

    
    response = chat.responses.create(model='gpt-4.1-nano', input=input, max_output_tokens=100)
    return response.output_text 




def recom_book_with_summary(question: str, openai_activate: bool=False)-> str:
    global chat 

    vector_books = init_vectorDB('' if not openai_activate else API_KEY)
    res: QueryResult
    
    if not openai_activate:  
        res = vector_books.query(query_texts=[question], n_results=1)
    else:
        open_embd = embd_funcs.OpenAIEmbeddingFunction(api_key=API_KEY, model_name='text-embedding-3-small')
        quest_embd = open_embd(question)
        res = vector_books.query(query_embeddings=quest_embd, n_results=1)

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

    response = chat.responses.create(model='gpt-4.1-nano', input=input, max_output_tokens=100, tools=tools)

    tool_call = response.output[0]
    args = json.loads(tool_call.arguments)

    summary = get_summary_by_title(args['title'])

    input.append(tool_call)
    input.append({
        "type": "function_call_output",
        "call_id": tool_call.call_id,
        "output": summary
    })

    return chat.responses.create(model="gpt-4.1-nano", input=input, tools=tools).output_text



def get_summary_by_title(title: str) -> str:
    
    with open('resource/books.json', 'r') as json_file:
        books: list[Book] = json.load(json_file)
        for book in books:
            if book['title'] == title:
                return f"Short description of the book: {book['description']}"


if __name__ == '__main__':
    print(recom_title_book("I would like a book about an authoritarian regime."))
    print(recom_book_with_summary("I would like a book about an authoritarian regime."))