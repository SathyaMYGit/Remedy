# File: app.py

import os
import logging
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load env vars
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    logging.error("OPENAI_API_KEY not set in environment.")
    exit(1)

# OpenAI model client
model_client = OpenAIChatCompletionClient(model="gpt-4", api_key=api_key)

# Define agents
parser_agent = AssistantAgent(
    name="parser_agent",
    model_client=model_client,
    system_message=(
        "Parse input like 'Name: Asha, Age: 5, Gender: Female, Symptom: cough' "
        "and output JSON with keys: name, age, gender, symptom."
    ),
)

finder_agent = AssistantAgent(
    name="finder_agent",
    model_client=model_client,
    system_message=(
        "Given user info JSON, suggest child-safe remedies if age<10, otherwise adult ones. "
        "Output JSON with remedy_name, ingredients, steps, dosage."
    ),
)

safety_agent = AssistantAgent(
    name="safety_agent",
    model_client=model_client,
    system_message=(
        "Provide safety warnings based on remedy and age (e.g., avoid honey under age 1)."
    ),
)

formatter_agent = AssistantAgent(
    name="formatter_agent",
    model_client=model_client,
    system_message="Format info into a user-friendly reply including ingredients, steps, dosage, and safety."
)

# Team setup
team = RoundRobinGroupChat(
    participants=[parser_agent, finder_agent, safety_agent, formatter_agent],
    termination_condition=MaxMessageTermination(4),
)

# Flask app
app = Flask(__name__)
CORS(app, origins="*")


# 🚀 Async route for remedy
@app.route("/remedy", methods=["POST"])
async def generate_remedy():
    data = request.get_json()
    user_input = data.get("user_input")
    if not user_input:
        return jsonify({"error": "user_input is required"}), 400

    # Run the agent team and get TaskResult
    result = await team.run(task=user_input)

    # Return TaskResult as JSON
    return jsonify(result.dict())


if __name__ == "__main__":
    app.run(port=8000, debug=True)
