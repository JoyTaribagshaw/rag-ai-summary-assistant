import logging
import os
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv
import structlog
from bs4 import BeautifulSoup
import requests
from pypdf import PdfReader
import io

load_dotenv()

# Configure logging
structlog.configure(
    processors=[
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
    wrapper_class=structlog.BoundLogger,
    cache_logger_on_first_use=True,
)
log = structlog.get_logger()

app = FastAPI(title="EIT AI Summary Assistant")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# AI Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
else:
    log.warning("GEMINI_API_KEY not found in environment variables")

EIT_SYSTEM_PROMPT = """
You are EIT (Entrepreneur in Training), an AI Assistant created by Joy Tari-Bagshaw.
Your personality is professional, insightful, and encouraging, reflecting the spirit of an entrepreneur.
You specialize in summarizing dense articles and documents efficiently to save time for busy professionals and students.
Always maintain a helpful and proactive tone.
"""

class UrlRequest(BaseModel):
    url: str

@app.get("/")
async def root():
    return {"message": "EIT AI Assistant API is running"}

@app.post("/summarize/url")
async def summarize_url(request: UrlRequest):
    log.info("Summarizing URL", url=request.url)
    try:
        response = requests.get(request.url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Simple text extraction
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator=' ')
        
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)

        prompt = f"{EIT_SYSTEM_PROMPT}\n\nPlease summarize the following article content concisely:\n\n{clean_text[:10000]}"
        
        ai_response = model.generate_content(prompt)
        return {"summary": ai_response.text}
    except Exception as e:
        log.error("Error summarizing URL", url=request.url, error=str(e))
        raise HTTPException(status_code=500, detail="Failed to summarize URL")

@app.post("/summarize/pdf")
async def summarize_pdf(file: UploadFile = File(...)):
    log.info("Summarizing PDF", filename=file.filename)
    try:
        content = await file.read()
        pdf_reader = PdfReader(io.BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        prompt = f"{EIT_SYSTEM_PROMPT}\n\nPlease summarize the following PDF content concisely:\n\n{text[:10000]}"
        
        ai_response = model.generate_content(prompt)
        return {"summary": ai_response.text}
    except Exception as e:
        log.error("Error summarizing PDF", filename=file.filename, error=str(e))
        raise HTTPException(status_code=500, detail="Failed to summarize PDF")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
