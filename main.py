import os
import pandas as pd
from dotenv import load_dotenv
from datasets import load_dataset
from sqlalchemy import create_engine
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent

# 1. Load the environment variables from .env
load_dotenv()

print("Fetching Global Population dataset from Hugging Face...")
try:
    # This dataset contains Country, Population, Area, etc.
    dataset = load_dataset("iamramzan/Global-Population-Data", split="train")
    df = pd.DataFrame(dataset)
    print("Dataset loaded successfully!")
except Exception as e:
    print(f"Dataset unreachable: {e}. Using fallback local data.")
    # Fallback data so the code never crashes
    df = pd.DataFrame({
        'Location': ['China', 'India', 'United States', 'Indonesia'],
        'Population': [1409670000, 1402737000, 340110988, 282477584],
        'Date': ['2023-12-31', '2024-07-01', '2024-07-01', '2024-06-30']
    })
# create a local SQLite database
engine = create_engine("sqlite:///world_data.db")
df['Population'] = df['Population'].str.replace(',', '').astype(float)
df.to_sql("population_stats", con=engine, if_exists="replace", index=False)
db = SQLDatabase(engine)

# set up agent
llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview", 
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0
)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
agent_executor = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True, # Print out intermediate steps
    agent_type="tool-calling", # Use tool-calling agent why?
    handle_parsing_errors=True
)

# Example query
print("\nAsking Agent...")
query = "What are the top 5 most populated locations in the database?"
result = agent_executor.invoke({"input": query})

print("\n" + "="*30)
print("FINAL ANSWER:", result["output"])