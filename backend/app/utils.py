import json
import re

def safe_json_parse(json_string: str):
    """
    Parses a JSON string that might be wrapped in markdown code blocks.
    """
    try:
        # The model sometimes wraps the JSON in markdown backticks
        if json_string.startswith("```json"):
            json_string = json_string.strip("```json\n").strip()
        if json_string.endswith("```"):
             json_string = json_string.rstrip("```").strip()

        # Sometimes models return text before the JSON
        json_match = re.search(r'(\{.*\}|\[.*\])', json_string, re.DOTALL)
        if json_match:
             json_string = json_match.group(0)

        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return None
