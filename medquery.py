# chatbot_dataset_sentence_chunks.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import time
import pyttsx3
import os

def clear_console():
    # Works for Windows, Mac, and Linux
    os.system('cls' if os.name == 'nt' else 'clear')

# Download NLTK sentence tokenizer (only once needed)
nltk.download("punkt")

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 170)  # speaking speed
engine.setProperty("volume", 1.0)  # max volume


# Load dataset
data = pd.read_csv("medquad.csv")

# Vectorize questions
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['question'])

# To store last full answer and chunks
last_chunks = []
last_index = 0

def chunk_answer(answer, max_length=120):
    """Split answer into chunks by sentences, not mid-word/mid-sentence."""
    sentences = nltk.sent_tokenize(answer)
    chunks, current = [], ""

    for sent in sentences:
        if len(current) + len(sent) <= max_length:
            current += " " + sent
        else:
            chunks.append(current.strip())
            current = sent
    if current:
        chunks.append(current.strip())
    return chunks

def stream_response(text, start_delay=1.5 ,line_delay=0.8, speak=True):
    #Stream sentences one by one like ChatGPT typing.
    clear_console()
    print("HealthBot is typing.........\n")
    time.sleep(start_delay)
    sentences = nltk.sent_tokenize(text)
    for sent in sentences:
        print("HealthBot:", sent.strip())
        if speak:
            engine.say(sent.strip())
            engine.runAndWait()
        time.sleep(line_delay)  # simulate typing speed
        
def chatbot_response(user_input):
    global last_chunks, last_index

    # Handle "more"
    if user_input.lower().strip() in ["more", "continue", "next"]:
        if last_chunks:
            if last_index < len(last_chunks):
                response = last_chunks[last_index]
                last_index += 1
                stream_response(response, start_delay=1,delay=0.8, speak=True)
                return None
            else:
                return "That’s all the information I have on this topic ✅"
        else:
            return "Please ask a health-related question first."

    # Find closest question
    user_vec = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_vec, X)
    index = similarities.argmax()
    score = similarities[0, index]

    if score < 0.3:
        return "I’m not sure about that. Please consult a doctor."

    # Store full answer split into chunks
    answer = data['answer'][index]
    last_chunks = chunk_answer(answer, max_length=800)
    last_index = 1
    stream_response(last_chunks[0], start_delay=1.5, line_delay=0.8, speak=True)
    return None

# Chat loop
print("HealthBot: Hello! Ask me a health question. Type 'bye' to exit.")
while True:
    user = input("You: ")
    if user.lower() == "bye":
        print("HealthBot: Take care! Goodbye 👋")
        engine.say("Take care! Goodbye.")
        engine.runAndWait()
        break
    response=chatbot_response(user)
    if response:
        print("HealthBot:", response)
        engine.say(response)
        engine.runAndWait()










