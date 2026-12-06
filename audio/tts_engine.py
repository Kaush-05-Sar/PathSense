
import subprocess
import base64


class TTSEngine:

    def __init__(self, rate=0, volume=100):
        self.rate = rate
        self.volume = volume
        print("PathSense TTS engine initialized.")

    def speak(self, message):

        if not message:
            return

        print(f"PathSense: {message}")

        encoded_message = base64.b64encode(
            message.encode("utf-16le")
        ).decode("ascii")

        powershell_script = f"""
        Add-Type -AssemblyName System.Speech

        $text = [System.Text.Encoding]::Unicode.GetString(
            [System.Convert]::FromBase64String('{encoded_message}')
        )

        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer

        $speaker.Rate = {self.rate}
        $speaker.Volume = {self.volume}

        $speaker.Speak($text)
        $speaker.Dispose()
        """

        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                powershell_script
            ],
            check=True
        )
