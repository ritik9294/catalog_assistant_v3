from pydantic import BaseModel
from typing import List, Optional, Any

# --- Identification ---
class ProductIdentity(BaseModel):
    product_name: str
    is_branded: bool
    brand_name: Optional[str] = None

class IdentificationResponse(BaseModel):
    products: List[ProductIdentity]

# --- Quality Check ---
class QualityCheckResponse(BaseModel):
    human_present: bool
    watermark_present: bool
    background_cluttered: bool
    is_blurry: bool
    is_screenshot: bool
    # Additional logic helper
    issues: List[str] = []

# --- Enhancement ---
class EnhancementRequest(BaseModel):
    image_base64: str
    issues: List[str]

# --- Critical Attributes / Questions ---
class QuestionRequest(BaseModel):
    product_name: str
    brand_name: Optional[str] = None

class QuestionResponse(BaseModel):
    questions: List[str]

# --- SKU Questions (Branded) ---
class SKUQuestion(BaseModel):
    spec_name: str
    description: str
    options: List[str]

class SKUQuestionResponse(BaseModel):
    questions: List[SKUQuestion]

# --- Model Validation ---
class ModelValidationRequest(BaseModel):
    brand_name: str
    model_number: str
    product_name: str

class SpecificationItem(BaseModel):
    attribute: str
    value: str

class ModelValidationResponse(BaseModel):
    model_found: bool
    specifications: List[SpecificationItem]

# --- Listing Generation ---
class PricingItem(BaseModel):
    unit: str
    price_range: str

class ListingRequest(BaseModel):
    product_name: str
    brand_name: Optional[str] = None
    specs_input: str  # User provided answers combined
    customization_details: Optional[str] = None
    image_base64: Optional[str] = None # Optional because we might handle image separately

class ListingResponse(BaseModel):
    product_name: str
    specifications: List[SpecificationItem]
    primary_keyword: str
    description: str
    pricing: List[PricingItem]

# --- Catalog Images ---
class CatalogImageRequest(BaseModel):
    product_name: str
    specifications: List[SpecificationItem]
    image_base64: str

class CatalogImageResponse(BaseModel):
    images: List[str] # List of base64 strings
