from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import Organization, Project, User, utcnow, uuid_text
from ares.api.dependencies import is_valid_api_key


def _insert_if_absent(
    db: Session,
    model: type[Any],
    values: dict[str, Any],
    index_elements: list[str],
) -> None:
    """Insert a row idempotently without emitting duplicate-key errors under concurrent startup."""
    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        db.execute(pg_insert(model).values(**values).on_conflict_do_nothing(index_elements=index_elements))
        return
    if dialect_name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        db.execute(sqlite_insert(model).values(**values).on_conflict_do_nothing(index_elements=index_elements))
        return
    try:
        with db.begin_nested():
            db.add(model(**values))
            db.flush()
    except IntegrityError:
        pass


@dataclass(frozen=True)
class CurrentUser:
    id: str
    organization_id: str
    email: str


def _extract_token(x_ares_api_key: str | None, authorization: str | None) -> str | None:
    if x_ares_api_key:
        return x_ares_api_key
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def _normalise_email(raw: str) -> str:
    email = raw.strip().lower()
    if not email or len(email) > 320 or "@" not in email or any(c.isspace() for c in email):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid caller identity.")
    return email


def get_current_user(
    db: Session = Depends(get_db),
    x_ares_user_email: str | None = Header(default=None),
    x_ares_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> CurrentUser:
    """
    Resolve the calling user.

    * Valid API key  -> the key authenticates the calling application; `X-Ares-User-Email`
      names the end user on whose behalf it acts (trusted-frontend model).
    * No/invalid key -> only accepted when ALLOW_DEV_IDENTITY=true in a development
      environment (enforced at settings load). Otherwise 401.

    The email header alone is never sufficient to authenticate a caller outside development.
    """
    settings = get_settings()
    token = _extract_token(x_ares_api_key, authorization)

    if is_valid_api_key(token):
        email = _normalise_email(x_ares_user_email or "service@ares.local")
    elif token:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied: Invalid ARES API Key.")
    elif settings.allow_dev_identity and settings.is_development:
        email = _normalise_email(x_ares_user_email or "developer@local")
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    organization = db.scalar(select(Organization).where(Organization.name == "Local development"))
    if organization is None:
        _insert_if_absent(
            db,
            Organization,
            {"id": uuid_text(), "name": "Local development", "created_at": utcnow()},
            ["name"],
        )
        organization = db.scalar(select(Organization).where(Organization.name == "Local development"))
        assert organization is not None

    user = db.scalar(select(User).where(User.organization_id == organization.id, User.email == email))
    if user is None:
        _insert_if_absent(
            db,
            User,
            {
                "id": uuid_text(),
                "organization_id": organization.id,
                "email": email,
                "display_name": email.split("@")[0],
                "created_at": utcnow(),
            },
            ["organization_id", "email"],
        )
        user = db.scalar(select(User).where(User.organization_id == organization.id, User.email == email))
        assert user is not None

    default_project = db.scalar(
        select(Project).where(Project.organization_id == organization.id, Project.name == "Default project")
    )
    if default_project is None:
        _insert_if_absent(
            db,
            Project,
            {
                "id": uuid_text(),
                "organization_id": organization.id,
                "created_by_user_id": user.id,
                "name": "Default project",
                "description": "Local development project",
                "created_at": utcnow(),
            },
            ["organization_id", "name"],
        )
    db.commit()
    return CurrentUser(id=user.id, organization_id=organization.id, email=user.email)
