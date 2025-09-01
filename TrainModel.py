import pandas as pd
import os
# dataframe = pd.read_csv('data.csv')
api_key = os.environ['OPENAI_API_KEY']
print(api_key)

def upload_training_file():
    from openai import OpenAI
    client = OpenAI()
    response = client.files.list()
    print(response)

    response_create = client.files.create(
        file=open("data.jsonl", "rb"), purpose="fine-tune")
    print(response_create)

if __name__ == "__main__":
    upload_training_file()