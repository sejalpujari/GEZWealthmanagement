from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1 import auth, portfolio
from app.ml_model import load_and_train_model
import os
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(_: FastAPI):
    load_and_train_model()
    yield


app = FastAPI(title="WealthWise Advisor Backend", lifespan=lifespan)

frontend_origins = os.getenv("FRONTEND_ORIGINS", "")
origin_list = [o.strip() for o in frontend_origins.split(",") if o.strip()]
if not origin_list:
    origin_list = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "https://your-frontend.vercel.app",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origin_list,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["portfolio"])

@app.get("/")
def root():
    return {"message": "WealthWise Backend is running!"}
