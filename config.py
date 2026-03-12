import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # App Server Settings
    APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
    APP_PORT = int(os.getenv("APP_PORT", "5000"))
    APP_DEBUG = os.getenv("APP_DEBUG", "true").lower() == "true"

    
    # OpenAI API (Used for BOTH Chat + Embeddings)
    
    OPENAI_API_KEY = os.getenv("LLM_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    OPENAI_EMBED_MODEL = os.getenv(
        "OPENAI_EMBED_MODEL", "text-embedding-3-small"
    )
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

    
    # Prompt Files
    
    SYSTEM_PROMPT_FILE = os.getenv(
        "SYSTEM_PROMPT_FILE", "prompts/system_prompt.txt"
    )
    CUSTOMER_RULES_FILE = os.getenv(
        "CUSTOMER_RULES_FILE", "prompts/customer_rules.txt"
    )
    RAG_PROMPT_FILE = os.getenv(
        "RAG_PROMPT_FILE", "prompts/rag_prompt.txt"
    )

    
    # Scraper Settings
    
    COMPANY_WEBSITE_URL = os.getenv("COMPANY_WEBSITE_URL", "")
    SCRAPING_OUTPUT_FILE = os.getenv(
        "SCRAPING_OUTPUT_FILE",
        "backend/web_scraping/extracted_website_data.txt",
    )
    SCRAPER_MAX_PAGES = int(os.getenv("SCRAPER_MAX_PAGES", "120"))
    SCRAPER_MAX_DEPTH = int(os.getenv("SCRAPER_MAX_DEPTH", "4"))
    SCRAPER_TIMEOUT_SECONDS = int(os.getenv("SCRAPER_TIMEOUT_SECONDS", "12"))

    
    # RAG Retrieval Settings
    
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "8"))
    RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.25"))
    RAG_MAX_TOKENS = int(os.getenv("RAG_MAX_TOKENS", "600"))

    
    # File Paths
    
    RAG_CLEAN_PAGES_FILE = os.getenv(
        "RAG_CLEAN_PAGES_FILE", "data/processed/clean_pages.json"
    )
    RAG_CHUNKS_FILE = os.getenv(
        "RAG_CHUNKS_FILE", "data/processed/chunks.json"
    )
    RAG_INDEX_PATH = os.getenv(
        "RAG_INDEX_PATH", "data/vector/index.faiss"
    )
    RAG_METADATA_PATH = os.getenv(
        "RAG_METADATA_PATH", "data/vector/metadata.pkl"
    )

    TRANSCRIPT_DATA_FILE = os.getenv(
        "TRANSCRIPT_DATA_FILE", r"c:\Data Docs\Video text data.txt"
    )


settings = Settings()
