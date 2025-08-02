import sys
import os
print("Python sys.path:", sys.path)

from flask import Flask, request, jsonify
from flask_cors import CORS
from rag.ask import ask_question  # ✅ Import your RAG logic

app = Flask(__name__)
CORS(app)

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_question = data.get("question", "")

    if not user_question:
        return jsonify({"error": "No question provided"}), 400

    try:
        response = ask_question(user_question)
        return jsonify({"answer": response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
