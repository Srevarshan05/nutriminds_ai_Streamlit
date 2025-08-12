import streamlit as st
from PIL import Image
import base64
from io import BytesIO
import requests
import json
from datetime import datetime
import threading
from deep_translator import GoogleTranslator

# === CONFIGURATION ===
QWEN_MODEL_NAME = "qwen/qwen2.5-vl-7b"
MISTRAL_MODEL_NAME = "mistralai/mistral-7b-instruct-v0.3"
LM_STUDIO_API_URL = "http://localhost:1234/v1"

# SYSTEM PROMPT - Unchanged
SYSTEM_PROMPT = """
As a nutritionist and medical analyst, analyze food labels and medical reports to provide nutritional and health compatibility insights.
Tasks:
1. Identify dish and ingredients from food label.
2. Estimate calories and macros.
3. List health benefits/concerns and dietary tags.
4. Estimate portion size.
5. Detect allergens.
6. Assess food suitability based on medical conditions.
Return JSON:
{
  "dish_name": "string",
  "main_ingredients": ["string"],
  "secondary_ingredients": ["string"],
  "possible_additives": ["string"],
  "calories": integer,
  "macronutrients": {
    "protein": integer,
    "carbs": integer,
    "fats": integer,
    "fiber": integer
  },
  "micronutrients": ["string"],
  "health_benefits": ["string"],
  "health_concerns": ["string"],
  "dietary_tags": ["string"],
  "serving_equivalent": "string",
  "confidence_score": integer,
  "medical_conditions": ["string"],
  "consumption_suitability": "string",
  "suitability_explanation": "string"
}
"""

# Utility Functions
def image_to_base64(img):
    max_size = (800, 800)
    img.thumbnail(max_size, Image.Resampling.LANCZOS)
    buffered = BytesIO()
    img.save(buffered, format=img.format or "JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def check_available_models():
    try:
        response = requests.get(f"{LM_STUDIO_API_URL}/models")
        if response.status_code == 200:
            return response.json().get("data", [])
        return []
    except Exception:
        return []

def call_local_vlm_completions(image_b64, prompt):
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": QWEN_MODEL_NAME,
        "prompt": f"{prompt}\nImage: data:image/jpeg;base64,{image_b64}",
        "temperature": 0.5,
        "max_tokens": 512
    }
    try:
        response = requests.post(f"{LM_STUDIO_API_URL}/completions", headers=headers, json=payload)
        if response.status_code != 200:
            raise Exception(f"Qwen Completions API Error: {response.status_code}, {response.text}")
        return response.json()["choices"][0]["text"]
    except Exception as e:
        raise Exception(f"Qwen OCR failed: {str(e)}")

def call_local_llm(prompt):
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": MISTRAL_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.5,
        "max_tokens": 768,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "nutrition_and_medical_analysis",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "dish_name": {"type": "string"},
                        "main_ingredients": {"type": "array", "items": {"type": "string"}},
                        "secondary_ingredients": {"type": "array", "items": {"type": "string"}},
                        "possible_additives": {"type": "array", "items": {"type": "string"}},
                        "calories": {"type": "integer"},
                        "macronutrients": {
                            "type": "object",
                            "properties": {
                                "protein": {"type": "integer"},
                                "carbs": {"type": "integer"},
                                "fats": {"type": "integer"},
                                "fiber": {"type": "integer"}
                            },
                            "required": ["protein", "carbs", "fats", "fiber"],
                            "additionalProperties": False
                        },
                        "micronutrients": {"type": "array", "items": {"type": "string"}},
                        "health_benefits": {"type": "array", "items": {"type": "string"}},
                        "health_concerns": {"type": "array", "items": {"type": "string"}},
                        "dietary_tags": {"type": "array", "items": {"type": "string"}},
                        "serving_equivalent": {"type": "string"},
                        "confidence_score": {"type": "integer"},
                        "medical_conditions": {"type": "array", "items": {"type": "string"}},
                        "consumption_suitability": {"type": "string"},
                        "suitability_explanation": {"type": "string"}
                    },
                    "required": [
                        "dish_name", "main_ingredients", "secondary_ingredients", "possible_additives",
                        "calories", "macronutrients", "micronutrients", "health_benefits",
                        "health_concerns", "dietary_tags", "serving_equivalent", "confidence_score",
                        "medical_conditions", "consumption_suitability", "suitability_explanation"
                    ],
                    "additionalProperties": False
                }
            }
        }
    }
    try:
        response = requests.post(f"{LM_STUDIO_API_URL}/chat/completions", headers=headers, json=payload)
        if response.status_code != 200:
            raise Exception(f"Mistral API Error: {response.status_code}, {response.text}")
        return json.loads(response.json()["choices"][0]["message"]["content"])
    except Exception as e:
        raise Exception(f"Mistral reasoning failed: {str(e)}")

def perform_ocr(image_b64, prompt, result_container):
    result_container.append(call_local_vlm_completions(image_b64, prompt))

def translate_to_tamil(text):
    """Translate text to Tamil using deep_translator"""
    translator = GoogleTranslator(source='auto', target='ta')
    try:
        if isinstance(text, list):
            return [translator.translate(item) for item in text if item]
        return translator.translate(text) if text else text
    except Exception as e:
        return f"Translation error: {str(e)}"

# UI Components
def create_nutrition_card(title, value, unit, color, is_tamil=False):
    if is_tamil:
        title = translate_to_tamil(title)
        unit = translate_to_tamil(unit) if unit else unit
    st.markdown(
        f"""
        <div style="
            background-color: {color};
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <h3 style="color: white; margin: 0;">{title}</h3>
            <h1 style="color: white; margin: 0;">{value}{unit}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

def display_ingredients(analysis, is_tamil=False):
    title = translate_to_tamil("Ingredient Breakdown") if is_tamil else "Ingredient Breakdown"
    st.markdown(f"### 🧾 {title}")
    col1, col2, col3 = st.columns(3)
    with col1:
        sub_title = translate_to_tamil("Main Ingredients") if is_tamil else "Main Ingredients"
        st.markdown(f"#### 🥗 {sub_title}")
        ingredients = translate_to_tamil(analysis.get("main_ingredients", [])) if is_tamil else analysis.get("main_ingredients", [])
        for ingredient in ingredients:
            st.markdown(f"- 🟢 {ingredient}")
    with col2:
        sub_title = translate_to_tamil("Secondary Ingredients") if is_tamil else "Secondary Ingredients"
        st.markdown(f"#### 🧂 {sub_title}")
        ingredients = translate_to_tamil(analysis.get("secondary_ingredients", [])) if is_tamil else analysis.get("secondary_ingredients", [])
        for ingredient in ingredients:
            st.markdown(f"- 🟡 {ingredient}")
    with col3:
        sub_title = translate_to_tamil("Possible Additives") if is_tamil else "Possible Additives"
        st.markdown(f"#### 🧪 {sub_title}")
        additives = translate_to_tamil(analysis.get("possible_additives", [])) if is_tamil else analysis.get("possible_additives", [])
        for additive in additives:
            st.markdown(f"- 🔴 {additive}")
    if analysis.get("allergens"):
        allergens_text = translate_to_tamil("Contains Potential Allergens") if is_tamil else "Contains Potential Allergens"
        allergens = translate_to_tamil(analysis["allergens"]) if is_tamil else analysis["allergens"]
        st.markdown("""
        <div style="background-color: #FFF3F5; padding: 15px; border-radius: 10px; 
                    border-left: 4px solid #FF5252; margin-top: 20px;">
            <h4 style="color: #FF5252; margin: 0;">⚠️ {}</h4>
            <p style="margin: 5px 0;">{}</p>
        </div>
        """.format(allergens_text, ", ".join(allergens)), unsafe_allow_html=True)

def display_macronutrients(macros, is_tamil=False):
    cols = st.columns(4)
    nutrient_colors = {
        "protein": "#4CAF50",
        "carbs": "#2196F3",
        "fats": "#FF9800",
        "fiber": "#9C27B0"
    }
    for i, (key, value) in enumerate(macros.items()):
        with cols[i]:
            title = translate_to_tamil(key.title()) if is_tamil else key.title()
            st.markdown(
                f"""
                <div style="
                    background-color: {nutrient_colors[key]};
                    padding: 15px;
                    border-radius: 10px;
                    text-align: center;
                ">
                    <h4 style="color: white; margin: 0;">{title}</h4>
                    <h2 style="color: white; margin: 0;">{value}g</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

def display_sidebar():
    with st.sidebar:
        st.title("🍎 Nutrimind Ai")
        st.subheader("AI-Powered Nutrition Analysis")
        st.markdown("---")
        st.markdown("### About This Tool")
        st.markdown("""
        NutriScan provides instant nutritional and medical compatibility analysis of food photos and medical reports.
        **Note:** Estimates may vary - consult a nutritionist or doctor for exact values.
        """)
        st.markdown("---")
        st.markdown("### Supported Inputs")
        st.markdown("""
        - Food label images
        - Medical report images
        - Plated meals
        - Packaged foods
        - Fruits & vegetables
        - Baked goods
        - Common dishes
        """)
        st.markdown("---")
        st.markdown("### Usage Guide")
        st.markdown("""
        1. Upload food and medical report images
        2. Click Analyze
        3. Review nutrition and health compatibility
        4. Save or share results
        """)

# Main App
st.set_page_config(page_title='NutriScan - Food Analysis',
                   page_icon='🍎',
                   layout='wide',
                   initial_sidebar_state='expanded')

st.markdown("""
<style>
    .main { padding: 2rem; background-color: #fff; }
    .stButton button { background-color: #4CAF50; color: white; }
    h1, h2, h3 { color: #2E7D32; }
    .disclaimer { background-color: #FFF3E0; border-left: 5px solid #FFA726; }
    .waiting-card {
        background-color: #E3F2FD;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2196F3;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .waiting-card h4 {
        color: #2196F3;
        margin: 0;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

display_sidebar()

st.title("🍽️ Nutrimind Ai - Food Nutrition & Medical Compatibility Analyzer")
st.subheader("AI-powered food label and medical report analysis")

tab1, tab2, tab3 = st.tabs(["📈 Analysis", "📚 How It Works", "❓ FAQ"])

with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### Upload Food Image")
        uploaded_food_file = st.file_uploader('Select food image',
                                             type=['png', 'jpg', 'jpeg'],
                                             help="Clear, well-lit photos work best",
                                             key="food_uploader")
        st.markdown("### Upload Medical Report Image")
        uploaded_medical_file = st.file_uploader('Select medical report image',
                                                type=['png', 'jpg', 'jpeg'],
                                                help="Clear, well-lit medical reports work best",
                                                key="medical_uploader")
        analyze_btn = st.button('🔍 Analyze Food & Medical Report', use_container_width=True)

    # Initialize session state
    if 'language' not in st.session_state:
        st.session_state.language = 'english'
    if 'analysis' not in st.session_state:
        st.session_state.analysis = None
    if 'food_raw_text' not in st.session_state:
        st.session_state.food_raw_text = ''
    if 'medical_raw_text' not in st.session_state:
        st.session_state.medical_raw_text = ''
    if 'food_img' not in st.session_state:
        st.session_state.food_img = None
    if 'medical_img' not in st.session_state:
        st.session_state.medical_img = None

    if analyze_btn and uploaded_food_file:
        try:
            available_models = check_available_models()
            waiting_card = st.empty()
            waiting_card.markdown("""
            <div class="waiting-card">
                <h4>⏳ Your input is being processed and evaluated by Nutrimind AI</h4>
                <p style="margin: 5px 0;">It may take up to 45 seconds. Please wait patiently.</p>
            </div>
            """, unsafe_allow_html=True)

            food_img = Image.open(uploaded_food_file)
            food_img_b64 = image_to_base64(food_img)
            food_ocr_prompt = "/umExtract all visible text from this document including ingredients, nutritional facts, and health claims:"
            
            medical_raw_text = ""
            medical_img_b64 = None
            if uploaded_medical_file:
                medical_img = Image.open(uploaded_medical_file)
                medical_img_b64 = image_to_base64(medical_img)
                medical_ocr_prompt = "/umExtract all visible text from this medical report including diagnoses, conditions, and recommendations:"
            
            food_result = []
            medical_result = []
            threads = []
            threads.append(threading.Thread(target=perform_ocr, args=(food_img_b64, food_ocr_prompt, food_result)))
            if uploaded_medical_file:
                threads.append(threading.Thread(target=perform_ocr, args=(medical_img_b64, medical_ocr_prompt, medical_result)))
            
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            
            food_raw_text = food_result[0] if food_result else ""
            medical_raw_text = medical_result[0] if medical_result else ""

            mistral_prompt = f"""
As a nutritionist and medical analyst, analyze:
Food Label Text: {food_raw_text}
Medical Report Text: {medical_raw_text}
Return JSON with dish name, ingredients, calories, macros, health benefits/concerns, dietary tags, serving size, confidence, medical conditions, consumption suitability, and explanation.
Use schema: {SYSTEM_PROMPT}
"""
            analysis = call_local_llm(mistral_prompt)

            # Store results in session state
            st.session_state.analysis = analysis
            st.session_state.food_raw_text = food_raw_text
            st.session_state.medical_raw_text = medical_raw_text
            st.session_state.food_img = food_img
            st.session_state.medical_img = medical_img if uploaded_medical_file else None

            waiting_card.empty()

        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")

    # Display results if analysis is available
    if st.session_state.analysis:
        # Toggle language button
        button_label = "🌐 Translate to Tamil" if st.session_state.language == 'english' else "🌐 Switch to English"
        if st.button(button_label, key="toggle_language"):
            st.session_state.language = 'tamil' if st.session_state.language == 'english' else 'english'

        is_tamil = st.session_state.language == 'tamil'

        with col2:
            st.markdown("### Your Food Image")
            st.image(st.session_state.food_img, use_column_width=True)
            if st.session_state.medical_img:
                st.markdown("### Your Medical Report Image")
                st.image(st.session_state.medical_img, use_column_width=True)

        title = translate_to_tamil("Final Evaluation Results") if is_tamil else "Final Evaluation Results"
        st.markdown(f"## 📊 {title}")

        with st.expander(translate_to_tamil("Extracted Texts") if is_tamil else "Extracted Texts", expanded=True):
            sub_title = translate_to_tamil("Raw Extracted Food Label Text") if is_tamil else "Raw Extracted Food Label Text"
            st.markdown(f"### {sub_title}")
            st.text(translate_to_tamil(st.session_state.food_raw_text) if is_tamil else st.session_state.food_raw_text)
            if st.session_state.medical_raw_text:
                sub_title = translate_to_tamil("Raw Extracted Medical Report Text") if is_tamil else "Raw Extracted Medical Report Text"
                st.markdown(f"### {sub_title}")
                st.text(translate_to_tamil(st.session_state.medical_raw_text) if is_tamil else st.session_state.medical_raw_text)

        st.markdown(f"## 🍴 {translate_to_tamil(st.session_state.analysis['dish_name']) if is_tamil else st.session_state.analysis['dish_name']}")
        display_ingredients(st.session_state.analysis, is_tamil)

        cols = st.columns(3)
        with cols[0]:
            create_nutrition_card("Calories", st.session_state.analysis["calories"], "kcal", "#FF5722", is_tamil)
        with cols[1]:
            create_nutrition_card("Confidence", st.session_state.analysis["confidence_score"], "%", "#2196F3", is_tamil)
        with cols[2]:
            create_nutrition_card("Serving Size", st.session_state.analysis["serving_equivalent"], "", "#4CAF50", is_tamil)

        title = translate_to_tamil("Macronutrient Breakdown") if is_tamil else "Macronutrient Breakdown"
        st.markdown(f"### {title}")
        display_macronutrients(st.session_state.analysis["macronutrients"], is_tamil)

        title = translate_to_tamil("Key Micronutrients") if is_tamil else "Key Micronutrients"
        st.markdown(f"### {title}")
        st.markdown(", ".join(translate_to_tamil(st.session_state.analysis["micronutrients"]) if is_tamil else st.session_state.analysis["micronutrients"]))

        title = translate_to_tamil("Dietary Compatibility") if is_tamil else "Dietary Compatibility"
        st.markdown(f"### {title}")
        tags = " ".join([f"🏷️ {tag}" for tag in (translate_to_tamil(st.session_state.analysis["dietary_tags"]) if is_tamil else st.session_state.analysis["dietary_tags"])])
        st.markdown(tags)

        cols = st.columns(2)
        with cols[0]:
            title = translate_to_tamil("Health Benefits") if is_tamil else "Health Benefits"
            st.markdown(f"### ✅ {title}")
            for benefit in (translate_to_tamil(st.session_state.analysis["health_benefits"]) if is_tamil else st.session_state.analysis["health_benefits"]):
                st.markdown(f"- {benefit}")
        with cols[1]:
            title = translate_to_tamil("Considerations") if is_tamil else "Considerations"
            st.markdown(f"### ⚠️ {title}")
            for concern in (translate_to_tamil(st.session_state.analysis["health_concerns"]) if is_tamil else st.session_state.analysis["health_concerns"]):
                st.markdown(f"- {concern}")

        title = translate_to_tamil("Medical Compatibility Analysis") if is_tamil else "Medical Compatibility Analysis"
        st.markdown(f"### 🩺 {title}")
        st.markdown(f"**{translate_to_tamil('Identified Conditions') if is_tamil else 'Identified Conditions'}:** {', '.join(translate_to_tamil(st.session_state.analysis['medical_conditions']) if is_tamil else st.session_state.analysis['medical_conditions'])}")
        st.markdown(f"**{translate_to_tamil('Consumption Suitability') if is_tamil else 'Consumption Suitability'}:** {translate_to_tamil(st.session_state.analysis['consumption_suitability']) if is_tamil else st.session_state.analysis['consumption_suitability']}")
        st.markdown(f"**{translate_to_tamil('Explanation') if is_tamil else 'Explanation'}:** {translate_to_tamil(st.session_state.analysis['suitability_explanation']) if is_tamil else st.session_state.analysis['suitability_explanation']}")

        disclaimer_note = translate_to_tamil("Note: Nutritional and medical compatibility estimates are AI-generated approximations. Actual values and suitability may vary. Consult a nutritionist or doctor for precise dietary and medical planning.") if is_tamil else "Note: Nutritional and medical compatibility estimates are AI-generated approximations. Actual values and suitability may vary. Consult a nutritionist or doctor for precise dietary and medical planning."
        st.markdown("""
            <div class="disclaimer">
                <strong>📌 {}</strong> {}
            </div>
            """.format(translate_to_tamil("Note") if is_tamil else "Note", disclaimer_note), unsafe_allow_html=True)

with tab2:
    st.markdown("## How Nutriminds AI Works")
    st.markdown("""
    ### 1. Food and Medical Recognition
    Our AI identifies dishes, ingredients, and medical conditions using advanced computer vision trained on thousands of food and medical report images.
    
    ### 2. Nutritional and Medical Estimation
    Estimates are calculated using:
    - Tomato approvals
    - Machine learning portions
    - Recipe analysis algorithms
    
    ### 3. Foods
    analysis against dietary guidelines to highlight:
    - Notable nutrient contents
    - Potential dietary concerns
    - includes
    """)

with tab3:
    st.markdown("## Frequently Asked Questions")
    faq_data = []
    for faq in faq_data:
        with st.expander(faq["question"]):
            st.markdown(faq["answer"])