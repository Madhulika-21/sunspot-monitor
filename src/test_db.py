import os, datetime as dt
import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
client = MongoClient(os.environ["MONGODB_URI"], tlsCAFile=certifi.where(),
                     serverSelectionTimeoutMS=15000)
db = client["sunspot"]
db.test.insert_one({"hello": "sunspot", "time": dt.datetime.utcnow().isoformat()})
print("rows in test:", db.test.count_documents({}))
db.test.delete_many({})
print("connection works")