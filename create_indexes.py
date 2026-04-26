# create_indexes.py
from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType
import os

c = QdrantClient(
    url=os.environ['QDRANT_URL'],
    api_key=os.environ['QDRANT_API_KEY']
)

# Create keyword index for medicine_name
try:
    c.create_payload_index(
        collection_name="medicines",
        field_name="medicine_name",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    print("✓ Created index for medicine_name")
except Exception as e:
    print(f"! Index for medicine_name: {e}")

# Create keyword index for active_ingredients (for filtering)
try:
    c.create_payload_index(
        collection_name="medicines",
        field_name="active_ingredients",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    print("✓ Created index for active_ingredients")
except Exception as e:
    print(f"! Index for active_ingredients: {e}")

print("\nDone!")