
from fastapi import APIRouter, Depends
from app.services.rag_service import RAGService
from pydantic import BaseModel

class TherapyProgressionRequest(BaseModel):
    user_id: str
    game_performance: dict
    emotion_data: dict
    sign_language_output: str

router = APIRouter()

rag_service = RAGService()

# 2. The "Content Retrieval Agent" (The Librarian)
def content_retrieval_agent(query: str):
    """Executes the RAG pipeline to find relevant therapy content."""
    return rag_service.retrieve(query)

# 1. The "Therapy Progression Agent" (The Brain)
@router.post("/therapy_progression")
def therapy_progression_agent(request: TherapyProgressionRequest):
    """Monitors user performance and dynamically adjusts the therapy plan."""
    
    # Simple reasoning based on emotion
    if request.emotion_data.get('emotion') == 'frustration':
        query = "find an easier game"
    else:
        query = "find a similar game"

    # Delegate to Content Retrieval Agent
    retrieved_content = content_retrieval_agent(query)

    # Generate a recommendation
    user_status = f"User {request.user_id} is feeling {request.emotion_data.get('emotion')} while playing a game. Their performance was {request.game_performance}. They also signed: {request.sign_language_output}"
    recommendation = rag_service.generate(user_status, retrieved_content)

    return {"recommendation": recommendation}

# Placeholder for 3. The "Clinical Reporting Agent" (The Assistant)
# This would likely be a background task that runs periodically.
