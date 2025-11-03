from fastapi import FastAPI
from app.api.v1.endpoints import emotion, translation, agents, sign_language, recommendation, alphabet

app = FastAPI(title="Kleara AI Backend")

app.include_router(emotion.router)
app.include_router(translation.router)
app.include_router(agents.router)
app.include_router(sign_language.router)
app.include_router(recommendation.router)
app.include_router(alphabet.router)
