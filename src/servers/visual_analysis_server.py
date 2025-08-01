import os
import base64
import mimetypes

from pathlib import Path
from typing import Dict
from fastmcp import FastMCP

from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

GOOGLE_GEMINI_API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY")

mcp = FastMCP("VisualAnalysisServer")

def load_image_from_path(file_path: str) -> dict:
    """
    Loads an image from a server-accessible file path, encodes it to Base64,
    and determines its MIME type.

    Args:
        file_path: The absolute path to the image file, which must be
                   accessible by the server running this tool.

    Returns:
        A dictionary containing the 'base64_image_string' and 'mime_type',
        or an 'error' key if loading fails.
    """
    try:
        image_path = Path(file_path)

        if not image_path.exists():
            return {"error": f"File not found at path: {file_path}"}

        if not image_path.is_file():
            return {"error": f"Path is not a file: {file_path}"}

        try:
            with open(image_path, "rb") as f:
                image_data = f.read()
        except PermissionError:
            return {"error": f"Permission denied when reading file: {file_path}"}
        except IsADirectoryError:
            # Redundant defensive check in case the file changed between checks
            return {"error": f"Path is a directory, not a file: {file_path}"}

        base64_string = base64.b64encode(image_data).decode(encoding="utf-8")

        # Use str(image_path) for robust mimetype inference
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if not mime_type:
            mime_type = "application/octet-stream"

        return {
            "base64_image_string": base64_string,
            "mime_type": mime_type,
        }

    except FileNotFoundError:
        # In case of a race condition between exists() and open()
        return {"error": f"File not found at path: {file_path}"}
    except PermissionError:
        # In case of a race condition where permissions changed
        return {"error": f"Permission denied when reading file: {file_path}"}
    except IsADirectoryError:
        return {"error": f"Path is a directory, not a file: {file_path}"}
    except Exception as e:
        return {"error": f"Unexpected error occurred while loading the image: {str(e)}"}

@mcp.tool()
def get_image_description(file_path: str) -> str:
    """
    Performs a deep analysis of an image from path and returns a detailed,
    descriptive paragraph about its content. If the image is of a known landmark,
    it will be specifically identified. This description is intended to be used
    as a high-quality search query for a research tool.

    Args:
        file_path: The absolute path to the image file, which must be
                   accessible by the server running this tool.

    Returns:
        A single string containing a detailed description of the image.
        Returns an error message if analysis fails.
    """
    try:
        image_data = load_image_from_path(file_path)
        if "error" in image_data:
            return image_data["error"]
        
        image_bytes = base64.b64decode(image_data["base64_image_string"])

        # This explicitly creates the image part of the prompt using the official SDK type
        image_part = types.Part.from_bytes(
            mime_type=image_data["mime_type"],
            data=image_bytes
        )
        
        # --- prompt text ---
        prompt_text = (
            "Analyze this image in detail. Provide a concise, one-paragraph description. "
            "If it is a famous landmark, work of art, or specific location, identify it by name. "
            "Focus on the most important and defining elements in the image that would be useful for a web search. "
            "For example, instead of 'a building', say 'the Eiffel Tower in Paris'. "
            "Do not add any conversational filler; return only the description."
        )

        client = genai.Client(api_key=GOOGLE_GEMINI_API_KEY)
        # The generate_content call now uses the correctly typed image_part object
        response = client.models.generate_content(model="gemini-2.5-flash", contents=[image_part, prompt_text])
        
        # --- Return the single description string directly ---
        # The .strip() removes any leading/trailing newlines or spaces from the model's output
        description = response.text.strip()
        
        return description

    except Exception as e:
        return f"Error analyzing image: {e}"


if __name__ == "__main__":
    mcp.run(transport="stdio")