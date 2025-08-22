# app.py
from flask import Flask, render_template, request, jsonify
import requests
import time
import base64 # Used for image data handling if needed, though imagen-3.0 returns direct base64

app = Flask(__name__)

# IMPORTANT: API keys are handled by the Canvas environment.
# Leave them as empty strings. Canvas will inject the actual keys at runtime.
# DO NOT hardcode your API key here for production.
API_KEY = "AIzaSyCrlZTNIx_LAUT9mcdgKBxqNjwScr6XmvQ" # Will be populated by Canvas runtime

# Gemini API URLs for different models
GEMINI_TEXT_CODE_MODEL = "gemini-2.5-flash-preview-05-20"
GEMINI_IMAGE_MODEL = "imagen-3.0-generate-002"

# Base URL for Google Generative Language API
BASE_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

def call_gemini_api(model_name, payload, is_image_generation=False):
    """
    Makes a call to the Gemini API with exponential backoff.
    """
    url = f"{BASE_API_URL}/{model_name}:generateContent"
    if is_image_generation:
        url = f"{BASE_API_URL}/{model_name}:predict" # Imagen uses :predict endpoint

    headers = {
        'Content-Type': 'application/json',
    }
    
    # API key is typically a query parameter for these endpoints
    request_url = f"{url}?key={API_KEY}"

    retries = 0
    max_retries = 5
    while retries < max_retries:
        try:
            response = requests.post(request_url, headers=headers, json=payload)
            response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code in [429, 500, 503]: # Too Many Requests, Internal Server Error, Service Unavailable
                wait_time = 2 ** retries # Exponential backoff
                print(f"API call failed with status {e.response.status_code}. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
                retries += 1
            else:
                raise # Re-raise for other HTTP errors
        except requests.exceptions.RequestException as e:
            # Handle network-related errors (e.g., connection refused)
            print(f"Network error during API call: {e}. Retrying in 5 seconds...")
            time.sleep(5) # A fixed wait for network issues
            retries += 1
    raise Exception("Max retries exceeded for API call.")


@app.route('/', methods=['GET'])
def index():
    """
    Renders the main HTML page for multimodal generation.
    """
    return render_template('index.html')

@app.route('/generate_text', methods=['POST'])
def generate_content():
    """
    Handles the content generation request from the frontend.
    Generates text, code, or images based on output_type.
    """
    user_prompt = request.json.get('prompt', '')
    output_type = request.json.get('output_type', 'text') # Default to text

    if not user_prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400

    try:
        if output_type == 'text' or output_type == 'code':
            # Use gemini-2.5-flash-preview-05-20 for text and code generation
            # For code, the prompt itself guides the model to produce code.
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": user_prompt}
                        ]
                    }
                ]
            }
            response_data = call_gemini_api(GEMINI_TEXT_CODE_MODEL, payload)

            generated_text = ""
            if response_data.get('candidates') and response_data['candidates'][0].get('content') and \
               response_data['candidates'][0]['content'].get('parts') and \
               response_data['candidates'][0]['content']['parts'][0].get('text'):
                generated_text = response_data['candidates'][0]['content']['parts'][0]['text']
                
                # If code, try to find and format
                if output_type == 'code':
                    # Simple attempt to extract content within a code block if present
                    if "```" in generated_text:
                        # Find the first code block
                        start_index = generated_text.find("```")
                        end_index = generated_text.find("```", start_index + 3)
                        if start_index != -1 and end_index != -1:
                            # Extract code, removing the language hint if present
                            code_content = generated_text[start_index + 3:end_index].strip()
                            first_line_break = code_content.find('\n')
                            if first_line_break != -1 and not code_content[:first_line_break].strip().startswith("```"):
                                # Check if the first line is a language identifier (e.g., python)
                                if ' ' not in code_content[:first_line_break].strip():
                                    code_content = code_content[first_line_break+1:].strip()
                            return jsonify({"generated_code": code_content})
                        else:
                            # If no specific code block found, return entire text as code
                            return jsonify({"generated_code": generated_text})
                    else:
                        # If no code block markers, return the whole text as code
                        return jsonify({"generated_code": generated_text})
                else: # It's a text response
                    return jsonify({"generated_text": generated_text})
            else:
                return jsonify({"error": "No text content generated by the model or unexpected response structure."}), 500

        elif output_type == 'image':
            # Use imagen-3.0-generate-002 for image generation
            payload = {
                "instances": {
                    "prompt": user_prompt
                },
                "parameters": {
                    "sampleCount": 1
                }
            }
            response_data = call_gemini_api(GEMINI_IMAGE_MODEL, payload, is_image_generation=True)

            generated_image_url = None
            if response_data.get('predictions') and len(response_data['predictions']) > 0 and \
               response_data['predictions'][0].get('bytesBase64Encoded'):
                base64_image = response_data['predictions'][0]['bytesBase64Encoded']
                # Create a data URL for the image
                generated_image_url = f"data:image/png;base64,{base64_image}"
                return jsonify({"generated_image_url": generated_image_url})
            else:
                return jsonify({"error": "No image generated or unexpected API response structure."}), 500

        else:
            return jsonify({"error": "Invalid output type specified."}), 400

    except Exception as e:
        # Catch any errors during the process
        print(f"An error occurred during content generation: {e}")
        return jsonify({"error": f"Failed to generate content: {e}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=11023)
