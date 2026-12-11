import multiprocessing as mp
from typing import List, Dict, Any, Generator
from .model_manager import ModelManager
import logging
import sys
import torch

# set up logging with stream handler

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

class ModelWorker:
    def __init__(self, model_name: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.debug(f"Loading model {model_name} on device {self.device}")
        self.model, self.tokenizer = ModelManager().load_model(model_name)
        self.model.to(self.device)
        self.stream_states = {}


    def generate(self, prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.debug(f"Received prompts: {prompts}")

        # extract prompts and request IDs
        prompt_texts = [p.prompt for p in prompts]
        request_ids = [p.id for p in prompts]

        # tokenize all prompts in batch
        inputs = self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        logger.debug(f"Batch input shape: {inputs.input_ids.shape}")

        # generate text for all prompts in one batch
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=50, # generate up to 50 new tokens
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # decode all outputs
        generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        logger.debug(f"Generated texts: {generated_texts}")

        # map results back to request IDs
        results = [
            {
                'request_id': request_id,
                'generated_text': generated_text
            }
            for request_id, generated_text in zip(request_ids, generated_texts)
        ]

        return results


    def generate_forward_batch(self, prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return None


    @staticmethod
    def run(model_name: str, task_queue: mp.Queue, result_queue: mp.Queue):
        logger.debug("Waiting for debugger to attach ...")
        logger.debug("Debugger attached")

        worker = ModelWorker(model_name)
        logger.debug("Worker initialized")

        while True:
            logger.debug("Waiting for batch from queue ...")
            batch_data = task_queue.get()
            logger.debug(f"Received batch: {batch_data}")

            if batch_data is None: # shutdown signal
                logger.debug("Received shutdown signal")
                break

            batch, is_streaming = batch_data

            if is_streaming:
                # handle streaming generation
                result_queue.put(('stream', worker.generate_forward_batch(batch)))
            else:
                # handle regular generation
                result_queue.put(('complete', worker.generate(batch)))
                