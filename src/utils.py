import time
import sys

def slow_print(text, delay=0.03):
    """Prints text one character at a time to simulate typing."""
    for character in text:
        sys.stdout.write(character)
        sys.stdout.flush()
        time.sleep(delay)
    print() # Newline after the text is finished

def thinking_pause(seconds=2):
    """Simulates the AI 'thinking' with a pause."""
    slow_print("AI: Processing complex data structures and analytical models...", delay=0.05)
    time.sleep(seconds)