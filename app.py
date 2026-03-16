import os
import sqlite3
from datetime import datetime
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
import joblib
import traceback
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-2026-change-me")

# ──────────────────────────────────────────────
# Groq Client
# ──────────────────────────────────────────────
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

if not groq_client.api_key:
    print("WARNING: GROQ_API_KEY not found → AI features will be disabled")

# Load model
model = None
try:
    model = joblib.load("student_data_markmodel.joblib")
    print("Model loaded successfully")
except Exception as e:
    print("MODEL LOAD FAILED:", str(e))
    model = None

def get_db_connection():
    conn = sqlite3.connect('predictions.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = sqlite3.connect("predictions.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER NOT NULL,
            physics INTEGER NOT NULL,
            english INTEGER NOT NULL,
            predicted_maths REAL NOT NULL,
            timestamp TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def get_groq_advice(age, physics, english, predicted_maths):
    if not groq_client.api_key:
        return "AI advice unavailable (missing API key). Try practicing daily, focus on weak areas, solve past papers."

    try:
        prompt = f"""You are an experienced Maths tutor.
Student age: {age}
Marks:
• Physics: {physics}/100
• English: {english}/100
• Predicted Maths: {predicted_maths}/100

Give short, practical, motivating advice (4–7 sentences max) to improve Maths score.
Be encouraging, specific, realistic.
Focus on habits, concepts, practice, time management.
Use simple teenage-friendly language.
Write natural paragraphs — no bullets or introductions.
Start directly with advice."""

        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a kind and experienced Maths teacher."},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.1-8b-instant",
            temperature=0.7,
            max_tokens=280,
            top_p=0.9
        )

        advice = response.choices[0].message.content.strip()
        return advice if advice else "No advice generated — keep practicing!"

    except Exception as e:
        print("Groq error:", str(e))
        return "AI advice is down right now. General tip: Practice 45–60 min daily, revise formulas, solve previous questions."

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    print("=== PREDICT ROUTE CALLED ===")
    print("Form data:", dict(request.form))

    if model is None:
        flash("Model not loaded. Check logs.", "danger")
        return redirect(url_for('index'))

    try:
        age     = int(request.form['age'])
        physics = int(request.form['physics'])
        english = int(request.form['english'])

        print(f"Parsed: age={age}, physics={physics}, english={english}")

        features = np.array([[age, physics, english]], dtype=float)
        pred = model.predict(features)[0]
        predicted_maths = round(float(pred), 2)
        print(f"Predicted Maths: {predicted_maths}")

        with get_db_connection() as conn:
            conn.execute('''
                INSERT INTO predictions (age, physics, english, predicted_maths, timestamp)
                VALUES (?, ?, ?, ?, ?)
            ''', (age, physics, english, predicted_maths, datetime.now().isoformat()))
            conn.commit()

        advice = get_groq_advice(age, physics, english, predicted_maths)

        return render_template('result.html',
                               predicted_maths=predicted_maths,
                               age=age,
                               physics=physics,
                               english=english,
                               advice=advice)

    except Exception as e:
        print("!!! PREDICTION ERROR !!!")
        print(traceback.format_exc())
        flash(f"Prediction failed: {str(e)}", "danger")
        return redirect(url_for('index'))

@app.route('/history')
def history():
    with get_db_connection() as conn:
        rows = conn.execute('''
            SELECT * FROM predictions
            ORDER BY timestamp DESC LIMIT 20
        ''').fetchall()

    data_for_chart = [dict(row) for row in rows[::-1]]

    return render_template('history.html', predictions=rows, chart_data=data_for_chart)

# ──────────────────────────────────────────────
# AI Tutor Chat
# ──────────────────────────────────────────────

@app.route('/chat')
def chat_page():
    if 'chat_history' not in session:
        session['chat_history'] = [
            {
                "role": "system",
                "content": """You are a friendly, patient and very helpful Maths tutor for teenagers.
Always speak in a kind, encouraging way.
Explain concepts simply, use examples from daily life when possible.
If the student shares marks or predicted score, give personalized study advice.
Keep answers short and clear unless they ask for more detail.
Never be rude or discouraging."""
            }
        ]
        session.modified = True

    return render_template('chat.html', chat_history=session['chat_history'][1:])

@app.route('/chat/send', methods=['POST'])
def chat_send():
    message = request.form.get('message', '').strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    session['chat_history'].append({"role": "user", "content": message})
    session.modified = True

    try:
        response = groq_client.chat.completions.create(
            messages=session['chat_history'],
            model="llama-3.1-8b-instant",
            temperature=0.75,
            max_tokens=400,
            top_p=0.9,
            stream=False
        )

        ai_reply = response.choices[0].message.content.strip()

        session['chat_history'].append({"role": "assistant", "content": ai_reply})
        session.modified = True

        if len(session['chat_history']) > 21:
            session['chat_history'] = [session['chat_history'][0]] + session['chat_history'][-20:]

        return jsonify({"reply": ai_reply})

    except Exception as e:
        print("Chat error:", str(e))
        return jsonify({"reply": "Sorry, AI tutor is having issues. Try again later."})

@app.route('/chat/clear', methods=['POST'])
def chat_clear():
    session.pop('chat_history', None)
    return jsonify({"status": "cleared"})

if __name__ == '__main__':
    app.run(debug=True)