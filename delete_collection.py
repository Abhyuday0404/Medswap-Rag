from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient
import os

c = QdrantClient(url=os.environ['QDRANT_URL'], api_key=os.environ['QDRANT_API_KEY'])
c.delete_collection('medicines')
print('Collection deleted.')