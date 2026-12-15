from contextlib import asynccontextmanager
from typing import Literal, Optional
from urllib.parse import quote

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, Field

from backend.auth import (
    COOKIE_NAME,
    create_access_token,
    get_current_user,
    hash_password,
    resolve_user_from_token,
    verify_password,
)
from backend.config import FRONTEND_DIR, JWT_EXPIRY_HOURS
from backend.db import (
    VALID_LANGUAGES,
    VALID_LENGTHS,
    VALID_STYLES,
    create_user,
    get_preferences,
    get_user_by_email,
    init_db,
    update_preferences,
)
from backend.rag import generate_chat_response, get_exhibit, list_exhibits


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Curio — AI Museum Guide", lifespan=lifespan)

if (FRONTEND_DIR / "static").exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")
else:
    (FRONTEND_DIR / "static").mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


# --- Schemas ---

class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class PreferencesRequest(BaseModel):
    response_length: Literal["short", "medium", "detailed"]
    style: Literal["simple", "storyteller", "scholarly"]
    language: Literal["English", "Hindi", "Telugu"]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    exhibit_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1, max_length=1500)
    history: list[ChatTurn] = Field(default_factory=list)
    is_intro: bool = False


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=JWT_EXPIRY_HOURS * 3600,
        path="/",
    )


# --- Page Routes (only the 4 pages + /tap/{exhibit_id} NFC redirect) ---

@app.get("/", include_in_schema=False)
def serve_auth_page():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/preferences", include_in_schema=False)
def serve_preferences_page():
    return FileResponse(FRONTEND_DIR / "preferences.html")


@app.get("/home", include_in_schema=False)
def serve_home_page():
    return FileResponse(FRONTEND_DIR / "home.html")


@app.get("/chat", include_in_schema=False)
def serve_chat_page():
    return FileResponse(FRONTEND_DIR / "chat.html")


@app.get("/tap/{exhibit_id}", include_in_schema=False)
def handle_nfc_tap(exhibit_id: str, curio_token: Optional[str] = Cookie(default=None)):
    user = resolve_user_from_token(curio_token)
    target = f"/tap/{quote(exhibit_id, safe='')}"
    if not user:
        return RedirectResponse(
            url=f"/?next={quote(target, safe='')}",
            status_code=status.HTTP_302_FOUND,
        )
    if not get_exhibit(exhibit_id):
        return RedirectResponse(url="/home?error=not_found", status_code=status.HTTP_302_FOUND)
    return RedirectResponse(
        url=f"/chat?exhibit_id={quote(exhibit_id, safe='')}",
        status_code=status.HTTP_302_FOUND,
    )


# --- Auth Endpoints ---

@app.post("/api/signup")
def signup(payload: SignupRequest, response: Response):
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name is required.")

    existing = get_user_by_email(payload.email)
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    pw_hash = hash_password(payload.password)
    user = create_user(name=name, email=payload.email, password_hash=pw_hash)
    token = create_access_token(user_id=user["id"], email=user["email"])
    _set_auth_cookie(response, token)
    return {"token": token, "user": user}


@app.post("/api/login")
def login(payload: LoginRequest, response: Response):
    user_record = get_user_by_email(payload.email)
    if not user_record or not verify_password(payload.password, user_record["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user = {
        "id": user_record["id"],
        "name": user_record["name"],
        "email": user_record["email"],
    }
    token = create_access_token(user_id=user["id"], email=user["email"])
    _set_auth_cookie(response, token)
    return {"token": token, "user": user}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(key=COOKIE_NAME, path="/")
    return {"ok": True}


# --- Preferences Endpoints ---

@app.get("/api/preferences")
def read_preferences(current_user: dict = Depends(get_current_user)):
    prefs = get_preferences(current_user["id"])
    return {**prefs, "user": current_user}


@app.put("/api/preferences")
def save_preferences(payload: PreferencesRequest, current_user: dict = Depends(get_current_user)):
    if (
        payload.response_length not in VALID_LENGTHS
        or payload.style not in VALID_STYLES
        or payload.language not in VALID_LANGUAGES
    ):
        raise HTTPException(status_code=400, detail="Invalid preference value.")
    prefs = update_preferences(
        user_id=current_user["id"],
        response_length=payload.response_length,
        style=payload.style,
        language=payload.language,
    )
    return prefs


# --- Exhibits Endpoints ---

@app.get("/api/exhibits")
def get_exhibits():
    return {"exhibits": list_exhibits()}


@app.get("/api/exhibits/{exhibit_id}")
def get_exhibit_detail(exhibit_id: str):
    exhibit = get_exhibit(exhibit_id)
    if not exhibit:
        raise HTTPException(status_code=404, detail="Exhibit not found.")
    return exhibit


# --- Chat Endpoint ---

@app.post("/api/chat")
def chat(payload: ChatRequest, current_user: dict = Depends(get_current_user)):
    exhibit = get_exhibit(payload.exhibit_id)
    if not exhibit:
        raise HTTPException(status_code=404, detail="Exhibit not found.")

    prefs = get_preferences(current_user["id"])
    history_dicts = [turn.model_dump() for turn in payload.history]

    try:
        result = generate_chat_response(
            exhibit_id=payload.exhibit_id,
            message=payload.message,
            history=history_dicts,
            preferences=prefs,
            is_intro=payload.is_intro,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to generate museum guide response: {exc}",
        ) from exc

    return {
        "answer": result["answer"],
        "source": result["source"],
        "matched_exhibit_id": result["matched_exhibit_id"],
    }

