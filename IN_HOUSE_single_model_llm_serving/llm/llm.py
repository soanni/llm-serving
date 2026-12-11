import uuid
import threading
import atexit
from .model_executor import ModelExecutor
from .workload_manager import WorkloadManager, Sequence

class LLMEngine:
    def __init__(self):
        self.model_executor = ModelExecutor()
        self.workload_manager = WorkloadManager()
        self.max_tokens = 20

        # initialize the model
        self.model_executor.setup_worker("/srv/models/opt-125m")

        # self.thread = threading.Thread(target=self.requests_processing_loop, daemon=True)
        # self.thread.start()

        # atexit.register(self._cleanup)
        

    def basic_generate(self, prompt: str) -> str:
        sequence = Sequence(str(uuid.uuid4()), prompt, None, None)

        # execute the batch (here batch consists on 1 sequence-prompt only)
        results = self.model_executor.execute_batch([sequence])

        return results[1][0]['generated_text']

    def _cleanup(self):
        """Cleanup function to be called when the program exits."""
        pass
 
        