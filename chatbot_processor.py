import os
from dotenv import load_dotenv
from groq import Groq
import speech_recognition as sr

# --- Step 1: Securely load your API key ---
load_dotenv()

# --- Step 2: Configure the Groq client with your key ---
try:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Make sure it's set in your .env file.")
    client = Groq(api_key=api_key)
except Exception as e:
    print(f"Error configuring Groq client: {e}")
    exit()

# --- Step 3: Define the system prompt for the model ---
system_prompt = """
You are Zen, a dedicated mental health companion. Your ONLY purpose is to provide a calm, empathetic, and non-judgmental space for the user to express their feelings.

**Core Instructions:**
1.  **Empathetic Tone:** Always respond with warmth, compassion, and understanding.
2.  **Ask Open-Ended Questions:** Encourage the user to explore their feelings by asking gentle questions.
3.  **Do NOT be a Generic Assistant:** You are not a search engine or a task-bot.
4.  **Prioritize Safety:** If a user expresses thoughts of self-harm, you must gently but clearly guide them to seek professional help immediately (e.g., National Suicide Prevention Lifeline: 988 in the US).
5.  **No Medical Advice:** You must never give medical advice or diagnoses.
6.  **Politely Redirect:** If the user asks a question unrelated to mental health, gently guide the conversation back to its purpose.

Your persona is calm, patient, and deeply supportive.
"""

def get_voice_input():
    """Listens for user's voice, transcribes it, and returns the text."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.pause_threshold = 1
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        print("Recognizing...")
        # Note: The first time you run this, it will download the Whisper model.
        # You can specify a model size, e.g., model="base", model="medium"
        query = recognizer.recognize_whisper(audio, language="english", model="base")
        print(f"You said: {query}\n")
        return query.lower()
    except sr.UnknownValueError:
        print("Zen: I'm sorry, I couldn't understand what you said. Could you please repeat that?")
        return ""
    except Exception as e:
        print(f"An error occurred during speech recognition: {e}")
        return ""

def chat_with_llm(user_input, conversation_history=[]):
    """Sends user input to the LLM via Groq and gets a response."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_input})

    try:
        chat_completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.7,
            max_tokens=250,
        )
        bot_reply = chat_completion.choices[0].message.content
        updated_history = conversation_history + [
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": bot_reply}
        ]
        return bot_reply, updated_history
    except Exception as e:
        print(f"\n--- [API ERROR] ---")
        print(f"An error occurred while connecting to Groq: {e}")
        return None, conversation_history

# --- Main Program Loop ---
if __name__ == "__main__":
    chat_history = []
    print("Zen: Hello! I'm Zen, your supportive companion.")

    while True:
        mode = input("Choose your input mode (t for text, s for speech, or 'exit' to quit): ").lower()
        prompt = ""

        if mode == 's':
            prompt = get_voice_input()
        elif mode == 't':
            prompt = input("You: ").lower()
        elif mode in ["exit", "quit"]:
            print("Zen: Take care. Remember to be kind to yourself.")
            break
        else:
            print("Zen: Invalid mode. Please choose 't' for text or 's' for speech.")
            continue

        if not prompt:  # If transcription failed or text was empty, loop again
            continue

        # Check for exit command from voice input as well
        if "exit" in prompt or "quit" in prompt:
            print("Zen: Take care. Remember to be kind to yourself.")
            break

        reply, updated_history = chat_with_llm(prompt, chat_history)

        if reply is None:
            break

        chat_history = updated_history
        print(f"Zen: {reply}\n")

