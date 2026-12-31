
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from google import genai
from google.genai import types
from dotenv import load_dotenv
from PIL import Image
import os
import uuid
import json

# Load environment variables
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)

# Upload settings
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Gemini connection
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

# Supported image formats
ALLOWED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp"
}

ALLOWED_LANGUAGES = ["English", "Telugu", "Hindi"]

ALLOWED_MATERIALS = [
    "plastic",
    "glass",
    "metal",
    "cardboard",
    "paper",
    "fabric",
    "multilayer",
    "other",
    "unknown"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    if client is None:
        return jsonify({
            "error": "Gemini API key is missing. Check your .env file."
        }), 500

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "Please select an image."}), 400

    language = request.form.get("language", "English")

    if language not in ALLOWED_LANGUAGES:
        language = "English"

    try:
        # Validate uploaded image
        file.seek(0)
        image = Image.open(file)
        image_format = image.format
        image.verify()

        if image_format not in ALLOWED_FORMATS:
            return jsonify({
                "error": "Please upload JPG, PNG or WEBP."
            }), 400

        file.seek(0)
        image_bytes = file.read()

        # Multi-item and multi-material detection prompt
        prompt = f"""
You are EcoSort AI, an expert waste identification assistant.

Analyze the ENTIRE uploaded image.

MAIN TASK:
Detect ALL clearly visible waste and packaging items.
Do not identify only the main object.

For each detected item, identify:
1. Item name.
2. Every visible or reliably identifiable material.
3. The component made from each material.
4. Confidence for each material from 0 to 100.
5. Safety precautions for handling the item.
6. Preparation before disposal.
7. Disposal recommendation.

SUPPORTED MATERIALS:
- plastic
- glass
- metal
- cardboard
- paper
- fabric
- multilayer
- other
- unknown

EXAMPLES:

A glass bottle with a metal cap and fabric strap:
- Glass: bottle body
- Metal: cap
- Fabric: strap

A plastic water bottle:
- Plastic: bottle body
- Plastic: cap, if identifiable

A juice carton:
- Paperboard: outer body, if identifiable
- Plastic: lining or cap, only if identifiable
- Aluminium: only if there is sufficient evidence.
Never assume hidden layers from appearance alone.

RULES:
- Detect multiple separate packages in one image.
- Do not duplicate the same item.
- Distinguish metal from shiny plastic.
- Never invent hidden materials.
- Use unknown when material cannot be identified.
- Mention uncertainty clearly.
- Precautions must be practical and relevant.
- Mention sharp edges, broken glass or contamination when relevant.
- Do not recommend unsafe handling.
- Local recycling rules vary.
- Confidence must be an integer between 0 and 100.
- If no packaging is visible, return an empty items list.

LANGUAGE:
The selected language is {language}.

Write item names, component names, precautions,
preparation and disposal completely in {language}.

Keep material codes and JSON keys in English.

Return ONLY valid JSON in this structure:

{{
  "items": [
    {{
      "item_name": "Glass water bottle",
      "materials": [
        {{
          "material": "glass",
          "component": "Bottle body",
          "confidence": 95
        }},
        {{
          "material": "metal",
          "component": "Bottle cap",
          "confidence": 90
        }}
      ],
      "precautions": [
        "Handle carefully to avoid breaking the glass."
      ],
      "preparation": "Empty and rinse the bottle.",
      "disposal": "Reuse or use an accepted local glass recycling collection point."
    }}
  ]
}}
"""

        # Prepare image for Gemini
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=ALLOWED_FORMATS[image_format]
        )

        # Gemini AI analysis
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[prompt, image_part],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        result = json.loads(response.text)

        # Validate items
        items = result.get("items", [])

        if not isinstance(items, list):
            raise ValueError("Invalid AI response: items must be a list.")

        cleaned_items = []

        for item in items:

            if not isinstance(item, dict):
                continue

            materials = item.get("materials", [])

            if not isinstance(materials, list):
                materials = []

            cleaned_materials = []

            for material in materials:

                if not isinstance(material, dict):
                    continue

                material_name = str(
                    material.get("material", "unknown")
                ).lower()

                if material_name not in ALLOWED_MATERIALS:
                    material_name = "unknown"

                try:
                    confidence = int(material.get("confidence", 0))
                except (TypeError, ValueError):
                    confidence = 0

                confidence = max(0, min(100, confidence))

                cleaned_materials.append({
                    "material": material_name,
                    "component": str(
                        material.get("component", "Unknown component")
                    ),
                    "confidence": confidence
                })

            precautions = item.get("precautions", [])

            if not isinstance(precautions, list):
                precautions = [str(precautions)]

            cleaned_items.append({
                "item_name": str(
                    item.get("item_name", "Unknown item")
                ),
                "materials": cleaned_materials,
                "precautions": [
                    str(p) for p in precautions
                ],
                "preparation": str(
                    item.get("preparation", "Check the product label.")
                ),
                "disposal": str(
                    item.get("disposal", "Follow local disposal guidelines.")
                )
            })

        # Save uploaded image
        filename = secure_filename(file.filename)

        if not filename:
            filename = "uploaded_image"

        unique_name = str(uuid.uuid4()) + "_" + filename

        save_path = os.path.join(UPLOAD_FOLDER, unique_name)

        with open(save_path, "wb") as saved_file:
            saved_file.write(image_bytes)

        # Return complete analysis
        return jsonify({
            "message": "Multi-item analysis completed!",
            "items": cleaned_items,
            "total_items": len(cleaned_items),
            "language": language,
            "filename": unique_name
        })

    except Exception as e:

        print("GEMINI ACTUAL ERROR:", repr(e))

        return jsonify({
            "error": "Image analysis failed: " + str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
