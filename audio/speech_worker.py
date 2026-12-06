
import threading
import queue

class SpeechWorker:

    def __init__(self, tts_engine):
        self.tts_engine = tts_engine

        # Keep a small queue to avoid outdated announcements.
        self.speech_queue = queue.Queue(maxsize=2)

        self.running = True

        self.worker_thread = threading.Thread(
            target=self._process_queue,
            daemon=True
        )

        self.worker_thread.start()

    def announce(self, message):

        if not message:
            return

        try:
            self.speech_queue.put_nowait(message)

        except queue.Full:
            # Discard the oldest pending message.
            try:
                self.speech_queue.get_nowait()
                self.speech_queue.task_done()
            except queue.Empty:
                pass

            try:
                self.speech_queue.put_nowait(message)
            except queue.Full:
                pass

    def _process_queue(self):

        while self.running or not self.speech_queue.empty():

            try:
                message = self.speech_queue.get(timeout=0.2)

                try:
                    self.tts_engine.speak(message)
                finally:
                    self.speech_queue.task_done()

            except queue.Empty:
                continue

    def stop(self):

        self.running = False
        self.worker_thread.join()
