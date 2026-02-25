import base64
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT = """Describe this image extracted from a document in detail.

If it is a chart or graph:
- Identify the chart type (bar, line, pie, scatter, etc.)
- Describe the axes and their labels
- Note key data trends, peaks, and patterns
- List specific values where visible

If it is a diagram or flowchart:
- Describe the components and their relationships
- Note the flow direction and connections

If it is a photograph or illustration:
- Describe the subject matter and relevant details

Be specific and quantitative where possible. This description will be used
for semantic search, so include all searchable details."""


class ImageSummarizer:
    """Generates text descriptions of document images using GPT-4o Vision."""

    def __init__(self, client: AsyncOpenAI, model: str = "gpt-4o"):
        self.client = client
        self.model = model

    async def summarize(self, image_path: str) -> str:
        """Generate a text description of an image using GPT-4o Vision.

        Args:
            image_path: Path to the image file on disk.

        Returns:
            Text description of the image content.
        """
        logger.info(f"Summarizing image: {image_path}")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        # Determine MIME type from extension
        ext = image_path.rsplit(".", 1)[-1].lower()
        mime_map = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}
        mime_type = mime_map.get(ext, "image/png")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": SUMMARIZE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{b64_image}",
                            },
                        },
                    ],
                }
            ],
            max_tokens=500,
        )

        description = response.choices[0].message.content
        logger.info(f"Generated description ({len(description)} chars)")
        return description

    async def summarize_batch(self, image_paths: list[str]) -> list[str]:
        """Summarize multiple images sequentially to respect rate limits."""
        descriptions = []
        for path in image_paths:
            try:
                desc = await self.summarize(path)
                descriptions.append(desc)
            except Exception as e:
                logger.error(f"Failed to summarize {path}: {e}")
                descriptions.append(f"[Image at {path} - description unavailable]")
        return descriptions
