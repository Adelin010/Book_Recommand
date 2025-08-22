import chromadb
from pprint import pprint
import chromadb.utils.embedding_functions as embd_funcs
import json


def extract_books() -> tuple[list, list]:
    ''' Returns a tuple where at possition 0 will be a list of titles and 
    at possition 1 will be a list of descriptions for each book.'''
    titles, descriptions = [], []
    with open('resource/books.txt', 'r') as file:
        titles, descriptions

        lines = [line[:-1] for line in file.readlines() if line != '\n']
        titles = [' '.join(line.split(' ')[2:]) for line in lines[::2]]
        descriptions = lines[1::2]

    return (titles, descriptions)


def init_vectorDB(OpenAI_Key: str ='') -> chromadb.Collection:
    client = chromadb.Client()
    book_collection = client.get_or_create_collection('books')
    titles, descs = extract_books()
    # init the embedding model from the OpenAI
    if OpenAI_Key:
        openai_embd = embd_funcs.OpenAIEmbeddingFunction(
            api_key=OpenAI_Key,
            model_name='text-embedding-3-small'
        )

        vect_embd = openai_embd(descs)
        book_collection.add(ids=titles, documents=descs, embeddings=vect_embd)
    else:
        book_collection.add(ids=titles, documents=descs)

    return book_collection

def tests(OpenAI_Key: str):
    coll = init_vectorDB(OpenAI_Key)

    embd_func = embd_funcs.OpenAIEmbeddingFunction(api_key=OpenAI_Key, model_name="text-embedding-3-small")

    q = "I'm interested in a science fiction book about a town in US where there are birds"
    q_embd = embd_func(q)
    res = coll.query( query_embeddings=q_embd,
               n_results=2)
    
    pprint(res)


def tests_noOpenAI():
    coll = init_vectorDB()
    res = coll.query(query_texts=["I'm interested in a science fiction book about a town in US where there are birds"], 
               n_results=1)
    pprint(res)


if __name__ == '__main__':
    pass