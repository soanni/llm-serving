import multiprocessing as mp
from typing import List, Dict, Any, Generator
from .model_worker import ModelWorker
import logging
import sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

class ModelExecutor:
    def __init__(self):
        self.task_queue = mp.Queue() # model request queue
        self.result_queue = mp.Queue() # model result queue
        self.worker_process = None
        logger.debug('ModelExecutor initialized with queues')

    def setup_worker(self, model_name: str):
        logger.debug(f"Setting up worker with model: {model_name}")
        self.worker_process = mp.Process(
            target=ModelWorker.run,
            args=(model_name, self.task_queue, self.result_queue)
        )
        logger.debug("Starting worker process")
        self.worker_process.start()
        logger.debug("Worker process started")

    def execute_batch(self, prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not prompts:
            logger.debug("Empty batch received")
            return []
        logger.debug(f"Sending batch to worker: {prompts}")
        # send batch to worker
        # is_streaming set to False
        self.task_queue.put((prompts, False))

        # get results
        logger.debug("Waiting for results from worker")
        results = self.result_queue.get()
        logger.debug(f"Received results from worker: {results}")
        return results
        
        