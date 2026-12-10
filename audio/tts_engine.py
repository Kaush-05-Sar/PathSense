
import subprocess
import base64
import threading


class TTSEngine:

    def __init__(self, rate=2, volume=100):
        self.rate = rate
        self.volume = volume
        self._write_lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._process = None
        self._start_process()
        print("PathSense TTS engine initialized.")

    def _start_process(self):
        init_script = f"""
        Add-Type -AssemblyName System.Speech
        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $speaker.Rate = {self.rate}
        $speaker.Volume = {self.volume}
        [Console]::WriteLine("READY")
        while (($line = [Console]::ReadLine()) -ne $null) {{
            if ($line -eq "EXIT") {{
                break
            }} elseif ($line -eq "CANCEL") {{
                $speaker.SpeakAsyncCancelAll()
            }} elseif ($line.StartsWith("SPEAK:")) {{
                $b64 = $line.Substring(6)
                $text = [System.Text.Encoding]::Unicode.GetString(
                    [System.Convert]::FromBase64String($b64)
                )
                $speaker.Speak($text)
                [Console]::WriteLine("DONE")
            }}
        }}
        $speaker.SpeakAsyncCancelAll()
        $speaker.Dispose()
        """

        self._process = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                init_script
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1
        )
        # Wait briefly for READY signal so first speak is immediate.
        if self._process.stdout is not None:
            self._process.stdout.readline()

    def _ensure_process(self):
        if self._process is None or self._process.poll() is not None:
            self._start_process()

    def speak(self, message):

        if not message:
            return

        print(f"PathSense: {message}")

        encoded_message = base64.b64encode(
            message.encode("utf-16le")
        ).decode("ascii")

        with self._write_lock:
            self._ensure_process()
            if self._process and self._process.stdin:
                try:
                    self._process.stdin.write(f"SPEAK:{encoded_message}\n")
                    self._process.stdin.flush()
                except OSError:
                    pass
        # Keep the worker serial: it waits for this utterance to finish, while
        # cancel() can still terminate the child process from another thread.
        with self._read_lock:
            process = self._process
            if process and process.stdout is not None:
                try:
                    process.stdout.readline()
                except OSError:
                    pass

    def cancel(self):
        # System.Speech Speak() is synchronous inside PowerShell and cannot
        # read a CANCEL command until it finishes. Terminating the helper makes
        # cancellation immediate; the next utterance starts a fresh helper.
        with self._write_lock:
            if self._process and self._process.poll() is None and self._process.stdin:
                try:
                    self._process.kill()
                    self._process.wait(timeout=0.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                finally:
                    self._process = None

    def close(self):
        with self._write_lock:
            if self._process and self._process.poll() is None:
                try:
                    if self._process.stdin:
                        self._process.stdin.write("EXIT\n")
                        self._process.stdin.flush()
                    self._process.wait(timeout=1.0)
                except Exception:
                    self._process.kill()
                finally:
                    self._process = None
