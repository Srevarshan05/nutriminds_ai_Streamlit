# Nutri-Mind: AI-Powered Web Application for Personalized Nutritional Analysis and Medical Compatibility

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/Python-3.9.6-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io/)

## Overview

Nutri-Mind is an innovative, open-source web application designed to deliver personalized nutritional analysis and medical compatibility insights. Leveraging advanced AI technologies, it processes user-uploaded images of food labels and medical reports to extract and analyze data using a state-of-the-art vision-language model (VLM) and a fine-tuned local large language model (LLM). The application computes macronutrient profiles, identifies health benefits or concerns, and provides tailored recommendations based on the user's health conditions. Built with Streamlit for an intuitive interface, Nutri-Mind is ideal for health enthusiasts, dieticians, and researchers.

This repository supports a submission to *SoftwareX*, offering reproducible code, datasets, and comprehensive documentation for the described methodology.

## Features

- **User-Friendly Interface**: Streamlit-based UI for seamless interaction, allowing uploads of food and medical images with instant analysis.
- **Advanced OCR and NLP**: Utilizes Qwen2.5B VLM for precise text extraction and structuring from images of nutritional labels or medical reports.
- **Fine-Tuned LLM**: Employs a locally hosted Mistral-7B model, fine-tuned with a custom dataset from Open Food Facts, for accurate nutritional reasoning and health recommendations.
- **Macronutrient Analysis**: Automatically calculates and visualizes key macronutrients (proteins, carbs, fats, fiber).
- **Personalized Health Suggestions**: Analyzes food data alongside medical conditions to recommend suitability, portion sizes, or alternatives.
- **Multilingual Support**: Includes Tamil translation for broader accessibility using GoogleTranslator.
- **Local Deployment**: Runs on local hardware via LM Studio, ensuring data privacy and low latency.
- **Extensibility**: Modular design supports integration with additional LLMs or VLMs.

## Installation

### Prerequisites

- Python 3.9.6.
- A compatible GPU (recommended for LLM and VLM inference; CPU fallback available).
- LM Studio installed for local LLM hosting (download from [LM Studio website](https://lmstudio.ai/)).

### Step-by-Step Setup

1. **Clone the Repository**:
   ```
   git clone https://github.com/yourusername/nutri-mind.git
   cd nutri-mind
   ```

2. **Create a Virtual Environment**:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```
   The `requirements.txt` includes:
   - `streamlit==1.30.0` for the UI.
   - `Pillow==10.2.0` for image processing.
   - `requests==2.31.0` for API interactions.
   - `deep-translator==1.11.4` for multilingual support.

4. **Set Up Local LLM with LM Studio**:
   - Install LM Studio and load the fine-tuned Mistral-7B model (provided or fine-tuned as described below).
   - Start the local server to expose an API endpoint (default: `http://localhost:1234/v1`).
   - Update the API endpoint in `app.py` if necessary (e.g., `LM_STUDIO_API_URL`).

5. **Download Qwen2.5B VLM**:
   - The VLM is integrated via Hugging Face Transformers. Ensure access to the model repository.
   - Download model weights and place them in `models/qwen2.5b/` (if using a local setup).

## Usage

1. **Run the Application**:
   ```
   streamlit run app.py
   ```
   This launches the Streamlit UI at `http://localhost:8501`.

2. **Interact with the Tool**:
   - **Upload Images**: Provide food label images and optionally medical report images.
   - **Analysis**: The Qwen2.5B VLM extracts text, and the fine-tuned Mistral-7B model analyzes it to compute nutrients and health recommendations.
   - **Output**: View detailed reports, visualizations, and suggestions in the UI, with an option to toggle Tamil translation.

3. **Example Workflow**:
   - Upload a food label (e.g., a cereal box) and a medical report (e.g., indicating diabetes).
   - The system extracts nutrients, assesses compatibility, and suggests: "Recommended intake: Limited to 30g due to high carbs; alternative: Oatmeal."

## Fine-Tuning the LLM

The Mistral-7B model is fine-tuned using Low-Rank Adaptation (LoRA) for enhanced performance on nutritional reasoning tasks.
- **Process**: Conducted in Google Colab with GPU acceleration using the `peft` library from Hugging Face.
- **Hyperparameters**: Learning Rate: 1e-4, Epochs: 3, Batch Size: 8, Rank (r): 16, Alpha: 32.
- **Evaluation**: Post-fine-tuning, the model achieves high accuracy in inference for macronutrient calculations and personalized advice.
- **Output**: Fine-tuned adapters are saved and merged with the base model in LM Studio for deployment.

## Technologies Used

- **Frontend/UI**: Streamlit
- **Backend**: Python with Flask-like routing in Streamlit
- **LLM**: Mistral-7B (fine-tuned with LoRA)
- **VLM/OCR**: Qwen2.5B for image processing and text extraction
- **Database**: SQLite (for session management)
- **Local Hosting**: LM Studio
- **Translation**: GoogleTranslator

## Contributing

Contributions are welcome! Please fork the repository, create a feature branch, and submit a pull request with detailed descriptions of changes. Ensure code adheres to PEP 8 standards.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or support, please open an issue on the GitHub repository or contact the maintainers via email (included in the repository).

---

*Note: This README is tailored for submission to *SoftwareX* and reflects the project status as of 10:29 PM IST on Tuesday, August 12, 2025.*