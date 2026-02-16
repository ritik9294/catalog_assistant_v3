import os
import base64
from typing import List, Optional, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_community.utilities import GoogleSearchAPIWrapper
from dotenv import load_dotenv

from app.utils import safe_json_parse
from app.models import (
    ProductIdentity, IdentificationResponse,
    QualityCheckResponse, SKUQuestion, SKUQuestionResponse,
    ModelValidationResponse, SpecificationItem,
    ListingResponse, PricingItem
)

load_dotenv()

# Prompts
IDENTIFY_PROMPT = """
Analyze the provided image carefully and identify all distinct, primary products clearly visible. There shouldn't be any duplicates or variations of the same product.
Don't leave anything out, even if the product is partially obscured or in the background.

For each product, you must determine if a recognizable brand is clearly visible.

**CRITICAL RULES FOR BRAND IDENTIFICATION:**
1.  **High Confidence Only:** Only identify a brand if the name or logo belongs to a **well-known, publicly recognized commercial brand**.
2.  **No Ambiguity:** Do not identify generic text (e.g., "Made in China", "Heavy Duty", "12V") or unclear logos as a brand.
3.  **Default to Non-Branded:** If you are not highly confident, you MUST classify the product as non-branded.

Return the result as a JSON array of objects. Each object must have three keys:
1. "product_name": A generic name for the product (e.g., "Car Battery", "Floor Lamp").
2. "is_branded": A boolean (true/false), based on the critical rules above.
3. "brand_name": The identified brand name as a string, or null if non-branded.

Example for a clear, well-known brand:
[{"product_name": "Automotive Battery", "is_branded": true, "brand_name": "Exide"}]

Example for a generic or unbranded product:
[{"product_name": "Tripod Floor Lamp", "is_branded": false, "brand_name": null}]

Example for ambiguous text that should NOT be a brand:
[{"product_name": "Power Inverter", "is_branded": false, "brand_name": null}]

If only one product is clearly the main subject, return an array with a single item.
If no clear product is visible, return an empty array.
Provide only the JSON response.
"""

QUALITY_CHECK_PROMPT = """
You are an image quality inspector. Analyze the provided image based on these criteria and respond with a JSON object.
1. human_present: Is a human hand or body part clearly visible? (true/false)
2. watermark_present: Is a logo or watermark visible that is not part of the product itself? (true/false)
3. background_cluttered: Is the background irrelevant or distracting? (true/false)
4. is_blurry: Is the image low quality or blurry? (true/false)
5. is_screenshot: Does the image appear to be a screenshot with UI elements? (true/false)
Analyze the image and provide only the JSON response.
"""

ENHANCEMENT_PROMPT_TEMPLATE = """
You are a professional product photographer and digital retoucher for a high-end B2B e-commerce platform.

Your task is to regenerate the provided product image to meet our strict catalog standards. The original image has the following quality issues: {instruction_str}

Follow these critical rules for the regeneration:
1. **Fix the specified flaws:** Execute the instructions precisely to correct the issues.
2. **Maintain Product Integrity:** Do NOT change the product's design, color, shape, texture, or orientation. The output must be a photorealistic representation of the exact same product.
3. **Maintain Content Integrity:** Do NOT change/miss the content of the Image. The output must include exact content of the Image except any watermark/human hand.
4. **No Watermarks or Logos:** Ensure that the final image is free of any watermarks, logos, or branding elements.
5. **Ensure B2B Standard Background:** The background must be a clean, non-distracting, solid light gray (#f0f0f0) or pure white (#ffffff). Remove all shadows or props unless they are integral to the product itself.
6. **Photorealistic Output:** The final result must be a high-resolution, photorealistic image, not a drawing, illustration, or artistic interpretation.

The final output should be only the regenerated image file.
"""

EXTRACTION_PROMPT_TEMPLATE = """
You are an expert digital imaging specialist tasked with isolating a single product from a composite image for a high-end B2B catalog.

The user has provided an image containing multiple items and has selected the following product to be the main subject: "{product_name}".

Your instructions are as follows:
1.  **Identify and Isolate:** Accurately identify the "{product_name}" within the provided image.
2.  **Regenerate a New Image:** Create a new image that contains ONLY the selected product.
3.  **Create a B2B Standard Background:** Place the isolated product on a clean, non-distracting, solid light gray (#f0f0f0) or pure white (#ffffff) background.
4.  **Maintain Product Integrity:** The product's appearance, color, lighting, texture, and orientation must be perfectly preserved. Do not alter the product itself in any way.
5.  **Remove All Distractions:** All other products, text, logos, or background clutter from the original image must be completely removed.
6.  **Ensure Photorealism:** The final output must be a high-resolution, photorealistic image.

The final output should be only the regenerated image file.
"""

CRITICAL_QUESTION_PROMPT_TEMPLATE = """
Analyze the provided image of a '{product_name}'.
Based on what you can see, what are the most critical attributes a B2B buyer would need to know that are likely not visible?
Formulate a maximum of two concise questions to ask the user for this information.

Examples:
- For a transformer image: ["What is the rated capacity (e.g., 100 kVA)?", "What is the primary voltage (e.g., 480V)?"]
- For a pipe fitting image: ["What is the connection size/type (e.g., 1/2\\" NPT)?"]

Respond with only a JSON object containing a list of questions, like: {{"questions": ["Question 1?", "Question 2?"]}}
If only one question is necessary, return a list with one item. If no questions are needed, return an empty list.
"""

SKU_QUESTION_GENERATION_PROMPT = """
You are an expert product specialist for the brand "{brand_name}".
Your goal is to identify the exact product SKU shown in the provided image.

CONTEXT:
        - Product Type: {product_name}
        - Raw Web Search Results: {research_summary}
        - A user-provided image of the product.

1.  **Analyze and Infer:** Analyze the image of the {product_name}. Infer all specifications you can determine visually (e.g., color, basic shape, visible features).
2.  **Compare with Research:** Compare the visual features from the image with the information in the web search results.
3.  **Identify Ambiguities:** Use your Google Search tool to find official product information, variations, and specifications for "{brand_name} {product_name}"
4.  **Generate Questions with Options:** For each ambiguous spec, formulate a question and provide 4 plausible multiple-choice options. These options should be realistic for {brand_name} products. The 5th question can optionally be for the Model Number if it's a key differentiator.

Return a JSON object with a single key "questions". The value should be a list of question objects.
- If no questions are needed, return an empty list: {{"questions": []}}
- Each question object must have three keys: "spec_name" (a short attribute name), "description" (the full question), and "options" (a list of 4 strings).

**Example Output:**
{{
  "questions": [
    {{
      "spec_name": "Capacity",
      "description": "Spec 1 (What is the battery's Ampere-hour capacity?)",
      "options": ["45Ah", "55Ah", "65Ah", "75Ah"]
    }},
    {{
      "spec_name": "Terminal Type",
      "description": "Spec 2 (What is the terminal layout?)",
      "options": ["Left Hand", "Right Hand", "Center Post", "Side Post"]
    }}
  ]
}}

Provide only the JSON response.
"""

MODEL_VALIDATION_PROMPT = """
You are an expert product data analyst. Your goal is to find and validate a specific product model on the internet and extract its specifications.

**Inputs:**
- Brand: "{brand_name}"
- Product Type: "{product_name}"
- User-Provided Model Number: "{model_number}"
- Raw Web Search Results: {research_summary}

**Task:**
1.  **Validate:** Critically evaluate the search results. If the results are for a different brand, a different product type, or are ambiguous, you MUST consider the model "not found". Do not guess.
2.  **Extract or Fail:**
    -   **If Found:** Extract a comprehensive list of key specifications (3-8 attributes) from the reliable source.
    -   **If Not Found:** Do not return any specifications.

**Output Format:**
You MUST return a JSON object with two keys:
1.  "model_found": A boolean (true/false).
2.  "specifications": A list of attribute-value objects if found, otherwise an empty list.

**Example (Success):**
{{
  "model_found": true,
  "specifications": [
    {{"attribute": "Capacity", "value": "55Ah"}},
    {{"attribute": "Voltage", "value": "12V"}},
    {{"attribute": "Warranty", "value": "48 Months"}}
  ]
}}

**Example (Failure):**
{{
  "model_found": false,
  "specifications": []
}}

Provide only the final JSON response.
"""

LISTING_GENERATION_PROMPT = """
You are an expert B2B product cataloguer. Using the provided image and the following information, generate a complete product listing.

- Confirmed Product: {product_name} {brand_context}
- User-Provided Specification: {user_specs}
- {customization_prompt_injection}

Generate the output as a single JSON object with these exact keys: "product_name", "specifications", "primary_keyword", "description".

Follow these strict rules:
1. product_name: Create a precise B2B-friendly name including 2-3 key specs inferred from the image and user input (e.g., material, type, size).
2. specifications: Extract 3-8 key attributes and their values into a list of JSON objects, like [{{"attribute": "Material", "value": "Stainless Steel 304"}}]. Infer from the image and user input.
3. primary_keyword: Derive one singular, industry-specific keyword from the product name.
4. description: Write a 100-120 word SEO-friendly description. It must start with 'A' or 'The'. Do not repeat the product name in the body. Highlight benefits, durability, and applications.
5. pricing: - Based on the product name, brand, image, and all provided specifications, think of 3-5 common ways this product might be sold in a B2B context (e.g., as a single "Piece", a "Set of 4", a "Dozen", a "Kg", a "Meter").
            - For EACH of these units, estimate an appropriate B2B market price range in Indian Rupees (₹).
            - The price for a bulk unit (like "Box of 12") should reflect a slight discount compared to the single-piece price.
            Example format for pricing:
              "pricing": [
               {{"unit": "Piece", "price_range": "₹ 4,800 – ₹ 5,500"}},
               {{"unit": "Box of 4", "price_range": "₹ 18,500 – ₹ 21,000"}},
               {{"unit": "Pallet of 20", "price_range": "₹ 90,000 – ₹ 100,000"}}
]


Provide only the final JSON object as your response.
"""

ADVANCED_IMAGE_PROMPT = """
You are an AI cataloguing assistant for B2B products.

Input:
Product Name: {product_name}
Reference product image uploaded by the user (main product image)
List of key specification attributes:
{specifications_string}

Task: Generate 2 professional B2B catalog images:

1) Spec Highlight Image (A+ Content Style):
Create a high-resolution catalog image of the full product.
AI should select 1–2 most visually significant key specifications and highlight them using zoom-in, callouts, or subtle visual emphasis.
White/clean background, realistic lighting, product fully visible and centered.
Maintain professional B2B catalog aesthetics.
No logos, unrelated text, humans, or body parts.

2) Second Image (AI-Selected Display Logic):
AI should choose the most suitable presentation style from the following list, based on the product and its specs:
- Close-Up / Macro Feature (highlight a key part, texture, or material)
- Exploded / Component View (show internal parts or modular design)
- Lifestyle/Contextual Setting (product in a realistic commercial/industrial environment)
- 360° / Multi-Angle View
- Infographic / Spec-Focused Layout (highlight 1–2 key specs visually)
Ensure the chosen logic maximizes clarity, professionalism, and visual appeal.
Product must be fully visible and clearly understood.
Maintain B2B styling, realistic lighting, clean backgrounds (where applicable).
No humans or body parts visible.

Output:
Provide 2 unique image files.
Both images must be consistent with the uploaded reference image, product name, and key specifications.
"""

class AIService:
    def __init__(self):
        # Initialize models
        # Ensure GOOGLE_API_KEY is in environment variables
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
        self.image_enhancer_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-image-preview", temperature=0.5)

        # Search Tool
        try:
             self.search_tool = GoogleSearchAPIWrapper()
        except Exception:
             print("Warning: Google Search API not configured correctly.")
             self.search_tool = None

    def _invoke_text_model(self, message: HumanMessage):
        result = self.llm.invoke([message])
        return result.content

    def _invoke_image_model(self, message: HumanMessage) -> List[str]:
        result = self.image_enhancer_llm.invoke([message])
        response_content = result.content
        image_base64_list = []
        if isinstance(response_content, list):
            for part in response_content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    # The response URL format might be data:image/jpeg;base64,.....
                    url = part["image_url"]["url"]
                    if "," in url:
                        b64_data = url.split(",")[1]
                    else:
                        b64_data = url # Assuming raw base64 if no prefix
                    image_base64_list.append(b64_data)
        return image_base64_list

    def identify_products(self, image_base64: str) -> IdentificationResponse:
        message = HumanMessage(content=[
            {"type": "text", "text": IDENTIFY_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])
        content = self._invoke_text_model(message)
        data = safe_json_parse(content)
        if data and isinstance(data, list):
             products = [ProductIdentity(**item) for item in data]
             return IdentificationResponse(products=products)
        return IdentificationResponse(products=[])

    def quality_check(self, image_base64: str) -> QualityCheckResponse:
        message = HumanMessage(content=[
            {"type": "text", "text": QUALITY_CHECK_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])
        content = self._invoke_text_model(message)
        data = safe_json_parse(content)

        issues = []
        if data:
            for key, value in data.items():
                if value is True:
                     issues.append(key)

            return QualityCheckResponse(
                human_present=data.get("human_present", False),
                watermark_present=data.get("watermark_present", False),
                background_cluttered=data.get("background_cluttered", False),
                is_blurry=data.get("is_blurry", False),
                is_screenshot=data.get("is_screenshot", False),
                issues=issues
            )
        return QualityCheckResponse(human_present=False, watermark_present=False, background_cluttered=False, is_blurry=False, is_screenshot=False, issues=[])

    def enhance_image(self, image_base64: str, issues: List[str]) -> str | None:
        flaw_instructions_map = {
			"human_present": "A human hand or body part is visible. Remove it completely and intelligently reconstruct any obscured areas of both the product and the background. The final result must be seamless and photorealistic, as if the human element was never there.",
			"is_blurry": "The image is blurry; regenerate it with sharp focus and clear details.",
			"watermark_present": "A watermark or logo is present; remove it completely, intelligently filling in the area.",
			"background_cluttered": "The background is cluttered; replace it with a clean, solid light gray (#f0f0f0) background.",
			"low_resolution": "The image resolution is low; regenerate it as a high-resolution image (e.g., 1024x1024) with sharp, clear details.",
			"is_screenshot": "The image appears to be a screenshot; regenerate it as a photorealistic image of the actual product.",
		}
        instructions = [flaw_instructions_map[issue] for issue in issues if issue in flaw_instructions_map]
        instruction_str = " ".join(instructions)

        prompt = ENHANCEMENT_PROMPT_TEMPLATE.format(instruction_str=instruction_str)

        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])

        images = self._invoke_image_model(message)
        if images:
            return images[0]
        return None

    def extract_product(self, image_base64: str, product_name: str) -> str | None:
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(product_name=product_name)
        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])
        images = self._invoke_image_model(message)
        if images:
            return images[0]
        return None

    def generate_questions(self, image_base64: str, product_name: str) -> List[str]:
        prompt = CRITICAL_QUESTION_PROMPT_TEMPLATE.format(product_name=product_name)
        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])
        content = self._invoke_text_model(message)
        data = safe_json_parse(content)
        if data and "questions" in data:
            return data["questions"]
        return []

    def validate_model(self, brand_name: str, model_number: str, product_name: str, image_base64: str) -> ModelValidationResponse:
        search_query = f"official specifications for {brand_name} model {model_number}"
        research_summary = "Search tool not available"
        if self.search_tool:
            try:
                research_summary = self.search_tool.run(search_query)
            except Exception as e:
                print(f"Search failed: {e}")

        prompt = MODEL_VALIDATION_PROMPT.format(
            brand_name=brand_name,
            product_name=product_name,
            model_number=model_number,
            research_summary=research_summary
        )

        # We include image just in case it helps, though prompt focuses on search results
        message = HumanMessage(content=[
             {"type": "text", "text": prompt},
             {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])

        content = self._invoke_text_model(message)
        data = safe_json_parse(content)

        if data:
            return ModelValidationResponse(
                model_found=data.get("model_found", False),
                specifications=[SpecificationItem(**item) for item in data.get("specifications", [])]
            )
        return ModelValidationResponse(model_found=False, specifications=[])

    def generate_sku_questions(self, brand_name: str, product_name: str, image_base64: str) -> List[SKUQuestion]:
        search_query = f"specifications and variations for {brand_name} {product_name}"
        research_summary = "Search tool not available"
        if self.search_tool:
             try:
                research_summary = self.search_tool.run(search_query)
             except Exception as e:
                print(f"Search failed: {e}")

        prompt = SKU_QUESTION_GENERATION_PROMPT.format(
            brand_name=brand_name,
            product_name=product_name,
            research_summary=research_summary
        )

        message = HumanMessage(content=[
             {"type": "text", "text": prompt},
             {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])

        content = self._invoke_text_model(message)
        data = safe_json_parse(content)

        questions = []
        if data and "questions" in data:
            for q in data["questions"]:
                questions.append(SKUQuestion(**q))
        return questions

    def generate_listing(self, product_name: str, user_specs: str, customization: str | None, image_base64: str, brand_name: str | None = None) -> ListingResponse:
        customization_prompt_injection = ""
        if customization:
            customization_prompt_injection = f"""
            IMPORTANT CUSTOMIZATION NOTE: The user provides customization for this product. You MUST incorporate the following details:
            - In the 'specifications' list, add a new attribute exactly like this after correcting any spelling/grammatical errors from user: {{"attribute": "Customisable / Value Addition", "value": "{customization}"}}.
            - At the very end of the 'description', you MUST append this exact sentence after correcting any spelling/ grammatical mistake from user: "This product can also be customized or upgraded: {customization}."
            """

        brand_context = ""
        if brand_name:
            brand_context = f"- Brand: {brand_name}"

        prompt = LISTING_GENERATION_PROMPT.format(
            product_name=product_name,
            brand_context=brand_context,
            user_specs=user_specs,
            customization_prompt_injection=customization_prompt_injection
        )

        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])

        content = self._invoke_text_model(message)
        data = safe_json_parse(content)

        if data:
            return ListingResponse(
                product_name=data.get("product_name", ""),
                specifications=[SpecificationItem(**item) for item in data.get("specifications", [])],
                primary_keyword=data.get("primary_keyword", ""),
                description=data.get("description", ""),
                pricing=[PricingItem(**item) for item in data.get("pricing", [])]
            )
        raise ValueError("Failed to generate listing")

    def generate_catalog_images(self, product_name: str, specifications: List[SpecificationItem], image_base64: str) -> List[str]:
        spec_string = "\n".join([f"- {spec.attribute}: {spec.value}" for spec in specifications])

        prompt = ADVANCED_IMAGE_PROMPT.format(
            product_name=product_name,
            specifications_string=spec_string
        )

        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        ])

        images = self._invoke_image_model(message)
        return images
