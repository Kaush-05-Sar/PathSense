
import threading
import queue


class SpeechWorker:

    def __init__(self, tts_engine):
        self.tts_engine = tts_engine

        # Keep only the most recent announcement to avoid stale speech lag.
        self.speech_queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self.active_target_id = None

        self.running = True

        self.worker_thread = threading.Thread(
            target=self._process_queue,
            daemon=True
        )

        self.worker_thread.start()

    def announce(self, message, target_id=None, interrupt=False):

        if not message:
            return

        if interrupt:
            self.cancel(target_id=None)

        with self._lock:
            self.active_target_id = target_id

        while True:
            try:
                self.speech_queue.put_nowait((message, target_id))
                break
            except queue.Full:
                try:
                    self.speech_queue.get_nowait()
                    self.speech_queue.task_done()
                except queue.Empty:
                    break

    def cancel(self, target_id=None):
        """Cancel pending/active speech, optionally only if it matches target_id."""
        with self._lock:
            if target_id is not None and self.active_target_id != target_id:
                return
            self.active_target_id = None

        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
                self.speech_queue.task_done()
            except queue.Empty:
                break

        if hasattr(self.tts_engine, "cancel"):
            self.tts_engine.cancel()

    def _process_queue(self):

        while self.running or not self.speech_queue.empty():

            try:
                item = self.speech_queue.get(timeout=0.1)
                message, target_id = item

                try:
                    with self._lock:
                        self.active_target_id = target_id
                    self.tts_engine.speak(message)
                finally:
                    self.speech_queue.task_done()

            except queue.Empty:
                continue

    def stop(self):

        self.running = False
        self.cancel()
        self.worker_thread.join(timeout=2.0)
        if hasattr(self.tts_engine, "close"):
            self.tts_engine.close()
