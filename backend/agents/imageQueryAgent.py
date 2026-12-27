from base64 import b64encode
from io import BytesIO

from PIL import Image

from .gemini import generate


def generate_query_from_image(image_bytes):
    try:
        with Image.open(BytesIO(image_bytes), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 16000000:
                raise ValueError()
            image.load()
            mime = Image.MIME[image.format]
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise ValueError("Upload a valid PNG or JPEG up to 16 megapixels.") from exc
    return generate(
        "Extract the MATLAB error and relevant code as a concise troubleshooting question. Preserve case.",
        image={"mimeType": mime, "data": b64encode(image_bytes).decode()},
    )["answer"]
