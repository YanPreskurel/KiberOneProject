from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

import webbrowser
from threading import Timer

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

def extract_film_title(generated_text: str) -> str:

    if not generated_text:
        return ""
    
    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()
    
    first_line = generated_text.strip().splitlines()[0]
    
    first_line = re.sub(r'^[\w\s]+[–—:]\s*', '', first_line).strip()
    return first_line

def generate_recommendation(mood):
    prompt = (f"Посоветуй один популярный фильм для человека с {mood} настроением. "
              f"Отвечай ТОЛЬКО названием фильма в кавычках. Пример: «Ирония судьбы». "
              f"Твой ответ:")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=35,           # достаточно для одного названия
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()



@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        mood = result["label"]

        if mood == "POSITIVE":
            recommendation = "У тебя отличное настроение!"
        elif mood == "NEGATIVE":
            recommendation = "Ты немного грустишь."
        else:
            recommendation = "Нейтральное настроение."

        ai_text = extract_film_title(generate_recommendation(mood))
        recommendation = f"Настроение: {mood}.<br>Рекомендация: {ai_text}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)

if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(port=5000, debug=True, use_reloader=False)