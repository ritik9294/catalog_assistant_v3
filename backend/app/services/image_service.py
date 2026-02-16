import base64
import io
from PIL import Image

class ImageService:
    @staticmethod
    def decode_image(base64_string: str) -> Image.Image:
        """Decodes a base64 string into a PIL Image."""
        try:
            # Handle data URI scheme if present
            if "," in base64_string:
                base64_string = base64_string.split(",")[1]

            image_data = base64.b64decode(base64_string)
            return Image.open(io.BytesIO(image_data))
        except Exception as e:
            raise ValueError(f"Invalid image data: {e}")

    @staticmethod
    def encode_image(image: Image.Image, format: str = "PNG") -> str:
        """Encodes a PIL Image into a base64 string."""
        buffered = io.BytesIO()
        image.save(buffered, format=format)
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    @staticmethod
    def rotate_image(base64_string: str, angle: float = -90) -> str:
        """Rotates an image by the specified angle."""
        image = ImageService.decode_image(base64_string)
        rotated_image = image.rotate(angle, expand=True)
        return ImageService.encode_image(rotated_image)

    @staticmethod
    def get_image_dimensions(base64_string: str) -> tuple[int, int]:
        """Returns the (width, height) of the image."""
        image = ImageService.decode_image(base64_string)
        return image.size
