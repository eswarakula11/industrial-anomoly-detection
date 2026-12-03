"""Model architecture inspection endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.services.architecture_service import get_model_architecture

router = APIRouter()


@router.get("/{model_id}/architecture")
async def get_model_architecture_endpoint(model_id: str, db: Session = Depends(get_db)):
    """Return architecture information for a registered model or ModelRun ID."""
    if not model_id:
        raise ValidationError("model_id is required")

    try:
        architecture = get_model_architecture(db, model_id)
        return create_response(architecture)
    except ValueError as exc:
        raise NotFoundError(str(exc))
    except RuntimeError as exc:
        raise ValidationError(str(exc))
