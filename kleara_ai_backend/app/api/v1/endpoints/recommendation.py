from fastapi import APIRouter
from app.services.rag_service import RAGService
from pydantic import BaseModel

router = APIRouter()
rag_service = RAGService()

# Load and embed knowledge base on startup
documents = rag_service.load_knowledge_base()
rag_service.create_embeddings(documents)

class RecommendationRequest(BaseModel):
    user_status: str

@router.post("/recommend")
async def recommend(request: RecommendationRequest):
    recommendation = rag_service.recommend(request.user_status)
    return {"recommendation": recommendation}
