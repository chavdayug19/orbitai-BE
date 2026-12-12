from types import SimpleNamespace

from fastapi import Depends, Header, HTTPException

from app.core.security import decode_token
from app.database.mongo import col, out


async def current_user(authorization: str = Header(default="")) -> SimpleNamespace:
    token = authorization.removeprefix("Bearer ").strip()
    uid = decode_token(token) if token else None
    d = await col("users").find_one({"_id": uid}) if uid else None
    if not d or not d.get("is_active", True):
        raise HTTPException(401, "Not authenticated. Log in again.")
    return SimpleNamespace(**out(d))


async def current_workspace(x_workspace_id: str = Header(default=""),
                            user: SimpleNamespace = Depends(current_user)) -> str:
    """Workspace isolation: user must be member of requested workspace."""
    if not x_workspace_id or not await col("workspace_members").find_one(
            {"user_id": user.id, "workspace_id": x_workspace_id}, {"_id": 1}):
        raise HTTPException(403, "No access to this workspace.")
    return x_workspace_id
