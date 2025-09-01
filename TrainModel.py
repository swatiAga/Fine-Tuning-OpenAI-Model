import pandas as pd
import os
from openai import OpenAI

# dataframe = pd.read_csv('data.csv')
api_key = os.environ['OPENAI_API_KEY']
print(api_key)
client = OpenAI(api_key=api_key)

def upload_training_file(filename="data.jsonl"):
    files = client.files.list()
    already_uploaded = False
    response_create = None
    for f in files.data:
        if f.filename == filename:
            already_uploaded = True
            response_create = f
            break
    if not already_uploaded:
        response_create = client.files.create(
            file=open("data.jsonl", "rb"), purpose="fine-tune")
    return response_create.id

def create_finetune(file_id="file-abc123"):
    response = client.fine_tuning.jobs.create(
        training_file=file_id,
        model="gpt-3.5-turbo"
    )
    print(response)

if __name__ == "__main__":
    file_id = upload_training_file()
    create_finetune(file_id)