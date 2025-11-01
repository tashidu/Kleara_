Kleara AI Backend

This repository contains the AI Backend for the Kleara project, responsible for sign language translation, emotion detection, and agentic AI logic. The backend is built using FastAPI and is designed to be modular, scalable, and production-ready.

Table of Contents

Project Structure

Overview of AI Logic

Endpoints

Usage

Environment Variables

Dependencies

Running the Server

Future Enhancements

Project Structure
ai_backend/
|
|-- app/
|   |-- main.py                   # FastAPI entrypoint
|   |-- api/v1/endpoints/
|   |   |-- translation.py        # Sign language translation endpoint
|   |   |-- emotion.py            # Emotion detection endpoint
|   |   |-- agents.py             # Agentic AI / RAG logic endpoint
|   |
|   |-- services/
|   |   |-- sign_translator.py    # Loads pretrained sign language model
|   |   |-- emotion_detector.py   # Loads pretrained emotion detection model
|   |   |-- plan_generator.py     # Agentic / RAG logic
|   |
|   |-- models/
|   |   |-- sign_model.h5         # Pretrained sign model
|   |   |-- emotion_model.h5      # Pretrained emotion detection model
|   |
|   |-- schemas/
|   |   |-- translation.py        # Pydantic models for sign requests
|   |   |-- emotion.py            # Pydantic models for emotion requests
|   |
|   |-- core/
|       |-- config.py             # Load environment variables / API keys
|
|-- data_collection/              # Optional scripts for gesture capture
|-- training/                     # Optional notebooks for model training
|-- requirements.txt
|-- .env
|-- .gitignore

Overview of AI Logic

The AI backend has three main components:

Sign Language Translation

Uses a pre-trained Keras/TensorFlow model (sign_model.h5) to convert video frames or images of hand gestures into text.

Core service: app/services/sign_translator.py

Example workflow:

Receive video frame from frontend/backend

Preprocess image (resize, normalize)

Run prediction with the model

Return JSON text output

Emotion Detection

Uses a pre-trained emotion detection model (emotion_model.h5) to identify user emotions from images or video frames.

Core service: app/services/emotion_detector.py

Workflow similar to sign translation: preprocess → predict → return emotion label

Agentic / RAG Logic

Optional AI agent logic for decision-making, recommendation, or game assistance.

Core service: app/services/plan_generator.py

Can integrate with OpenAI API or other knowledge sources.

Endpoints
Endpoint	Method	Description
/api/v1/translate/sign	POST	Accepts an image/video frame and returns the sign language translation text.
/api/v1/detect/emotion	POST	Accepts an image/video frame and returns the detected emotion label.
/api/v1/agent/get_plan	POST	Returns agentic plan or recommendation based on input context.

All endpoints accept JSON or multipart form-data for file uploads.

Usage

Ensure your virtual environment is activated:

source .venv/bin/activate  # Linux/Mac
.venv\Scripts\Activate     # Windows


Install dependencies (if not already installed):

pip install -r requirements.txt


Run the FastAPI server:

uvicorn app.main:app --reload


Open the interactive API docs:

http://127.0.0.1:8000/docs

Environment Variables

Create a .env file at the root with:

OPENAI_API_KEY=your_openai_api_key_here


app/core/config.py loads this configuration automatically.

Dependencies

fastapi – API framework

uvicorn – ASGI server

tensorflow – Pretrained model inference

opencv-python – Video/image processing

mediapipe – Hand landmark detection (optional)

openai – Optional RAG/agent integration

Future Enhancements

Video stream processing for real-time translation

Multi-frame aggregation for improved gesture accuracy

Integration with Unity frontend for live gameplay

Advanced agentic planning with context-aware AI