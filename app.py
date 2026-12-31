from fastapi import FastAPI
from model import BaseLLM
from mytokenizer import MyChatML
from pydantic import BaseModel
import torch
import pickle
import uvicorn


class UserMessageAndParams(BaseModel):
    input_text: str = 'Привет!'
    text_gen_method: str = 'temperature'
    top_k: int = 13


def load_model_and_tokenizer():
    with open('Trained models/my_tokenizer.pkl', 'rb') as f:
        loaded_tokenizer = pickle.load(f)
    loaded_model = BaseLLM(num_embeddings=len(loaded_tokenizer.base_vocab), embedding_dim=1024, max_text_len=1024)
    loaded_model.load_state_dict(torch.load('Trained models/best_model_sft.pt', map_location='cpu'))
    loaded_model.eval()
    return loaded_tokenizer, loaded_model


# Инициализируем объект класса приложения
app = FastAPI()
tokenizer, model = load_model_and_tokenizer()


@app.get("/")
def check_model():
    return {"message": "Hello User! LLM is ready to work."}


@app.post("/")
def generate_text(message_and_params: UserMessageAndParams):
    inference_chatml_dataset = MyChatML(instructions=[message_and_params.input_text], inputs=[''], outputs=[''])
    prompt, answer = inference_chatml_dataset[0]
    indices = torch.tensor(tokenizer.encode(prompt, add_eos=False), device='cpu').unsqueeze(dim=0)
    predictions = model.generate(indices=indices,
                                 eos_token_id=tokenizer.token_to_idx['<eos>'],
                                 pad_token_id=tokenizer.token_to_idx['<pad>'],
                                 max_new_tokens=100,
                                 method=message_and_params.text_gen_method,
                                 temperature=1,
                                 top_k=message_and_params.top_k)
    generated_text = tokenizer.decode(predictions.squeeze(dim=0).cpu().numpy())
    return {"message": f"{generated_text}"}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
