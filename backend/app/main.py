from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional

from app.services.ai_service import AIService
from app.services.image_service import ImageService
from app.models import (
    IdentificationResponse, QualityCheckResponse, EnhancementRequest,
    QuestionRequest, QuestionResponse, ModelValidationRequest, ModelValidationResponse,
    SKUQuestionResponse, ListingRequest, ListingResponse, CatalogImageRequest, CatalogImageResponse
)
from pydantic import BaseModel

app = FastAPI(title="AI Catalog Assistant API")

# Allow all origins for simplicity in development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ai_service = AIService()

class ImageRequest(BaseModel):
    image_base64: str

class ProductExtractionRequest(BaseModel):
    image_base64: str
    product_name: str

class RotationRequest(BaseModel):
    image_base64: str
    angle: float = -90

@app.get("/")
def read_root():
    return {"message": "AI Catalog Assistant API is running"}

@app.post("/api/identify", response_model=IdentificationResponse)
async def identify_products(request: ImageRequest):
    try:
        return ai_service.identify_products(request.image_base64)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/quality-check", response_model=QualityCheckResponse)
async def quality_check(request: ImageRequest):
    try:
        return ai_service.quality_check(request.image_base64)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/enhance", response_model=dict)
async def enhance_image(request: EnhancementRequest):
    try:
        enhanced_image = ai_service.enhance_image(request.image_base64, request.issues)
        if not enhanced_image:
             raise HTTPException(status_code=500, detail="Failed to enhance image")
        return {"image_base64": enhanced_image}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/extract", response_model=dict)
async def extract_product(request: ProductExtractionRequest):
    try:
        extracted_image = ai_service.extract_product(request.image_base64, request.product_name)
        if not extracted_image:
             raise HTTPException(status_code=500, detail="Failed to extract product")
        return {"image_base64": extracted_image}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-questions", response_model=QuestionResponse)
async def generate_questions(request: QuestionRequest, image_data: ImageRequest):
    # Note: QuestionRequest doesn't have image, so we expect client to send it separately or combined?
    # Let's redefine the request model for this endpoint to include image, or use a combined model.
    # Actually, QuestionRequest in models.py only has product_name/brand.
    # I should change the endpoint signature to accept a combined body or just take everything needed.
    pass

# Redefining the endpoint to take a combined body for clarity
class GenerateQuestionsRequest(BaseModel):
    product_name: str
    image_base64: str

@app.post("/api/generate-questions", response_model=QuestionResponse)
async def generate_questions_endpoint(request: GenerateQuestionsRequest):
    try:
        questions = ai_service.generate_questions(request.image_base64, request.product_name)
        return QuestionResponse(questions=questions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class SKUQuestionRequest(BaseModel):
    brand_name: str
    product_name: str
    image_base64: str

@app.post("/api/sku-questions", response_model=SKUQuestionResponse)
async def generate_sku_questions(request: SKUQuestionRequest):
    try:
        questions = ai_service.generate_sku_questions(request.brand_name, request.product_name, request.image_base64)
        return SKUQuestionResponse(questions=questions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class ValidateModelRequestCombined(BaseModel):
    brand_name: str
    model_number: str
    product_name: str
    image_base64: str

@app.post("/api/validate-model", response_model=ModelValidationResponse)
async def validate_model(request: ValidateModelRequestCombined):
    try:
        return ai_service.validate_model(request.brand_name, request.model_number, request.product_name, request.image_base64)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-listing", response_model=ListingResponse)
async def generate_listing(request: ListingRequest):
    if not request.image_base64:
        raise HTTPException(status_code=400, detail="Image is required")
    try:
        return ai_service.generate_listing(
            product_name=request.product_name,
            user_specs=request.specs_input,
            customization=request.customization_details,
            image_base64=request.image_base64,
            brand_name=request.brand_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-catalog-images", response_model=CatalogImageResponse)
async def generate_catalog_images(request: CatalogImageRequest):
    try:
        images = ai_service.generate_catalog_images(request.product_name, request.specifications, request.image_base64)
        return CatalogImageResponse(images=images)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/rotate-image", response_model=dict)
async def rotate_image(request: RotationRequest):
    try:
        rotated_image = ImageService.rotate_image(request.image_base64, request.angle)
        return {"image_base64": rotated_image}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
