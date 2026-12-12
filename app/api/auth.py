from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from pymongo.errors import DuplicateKeyError

from app.api.deps import current_user
from app.core.security import create_access_token, hash_password, verify_password
from app.database.mongo import col, doc

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterIn(BaseModel):
    email: EmailStr
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class WorkspaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


def _ws(w: dict) -> dict:
    return {"id": w["_id"], "name": w["name"]}


def _u(u) -> dict:
    return {"id": u["_id"] if isinstance(u, dict) else u.id, "email": u["email"] if isinstance(u, dict) else u.email,
            "name": u["name"] if isinstance(u, dict) else u.name}


async def _new_workspace(name: str, owner_id: str) -> dict:
    ws = doc(name=name, owner_id=owner_id, deleted_at=None)
    await col("workspaces").insert_one(ws)
    await col("workspace_members").insert_one(doc(workspace_id=ws["_id"], user_id=owner_id, role="owner"))
    return ws


@router.post("/register", status_code=201)
async def register(body: RegisterIn):
    email = body.email.lower()
    user = doc(email=email, name=body.name, password_hash=hash_password(body.password), is_active=True)
    try:
        await col("users").insert_one(user)  # unique index on email prevents races
    except DuplicateKeyError:
        raise HTTPException(409, "Email already registered.")
    ws = await _new_workspace(f"{body.name}'s Workspace", user["_id"])
    return {"token": create_access_token(user["_id"]), "user": _u(user), "workspaces": [_ws(ws)]}


@router.post("/login")
async def login(body: LoginIn):
    user = await col("users").find_one({"email": body.email.lower()})
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Invalid email or password.")
    return {"token": create_access_token(user["_id"]), "user": _u(user)}


@router.get("/me")
async def me(user: SimpleNamespace = Depends(current_user)):
    ids = [m["workspace_id"] async for m in col("workspace_members").find({"user_id": user.id})]
    wss = [w async for w in col("workspaces").find({"_id": {"$in": ids}, "deleted_at": None})]
    return {"user": _u(user), "workspaces": [_ws(w) for w in wss]}


@router.post("/workspaces", status_code=201)
async def create_workspace(body: WorkspaceIn, user: SimpleNamespace = Depends(current_user)):
    return _ws(await _new_workspace(body.name, user.id))
