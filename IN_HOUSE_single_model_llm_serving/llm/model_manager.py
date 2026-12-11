import os
from transformers import AutoTokenizer, AutoModelForCausalLM

class ModelManager:
    def __init__(self):
        self.model_dir = "model_cache"


    def load_model(self, model_name: str = '/srv/models/opt-125m') -> tuple[AutoModelForCausalLM, AutoTokenizer]:
        os.makedirs(self.model_dir, exist_ok=True)
        # load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return model, tokenizer