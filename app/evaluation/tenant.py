import os
import uuid

from dotenv import load_dotenv

load_dotenv()


def get_evaluation_tenant_id() -> str:
    """Tenant to evaluate against when running offline scripts.

    Offline evaluation has no authenticated user, so the tenant is
    set explicitly by the operator in .env (EVALUATION_TENANT_ID),
    never inferred or defaulted, so evaluation can't silently read
    another tenant's documents.
    """

    value = os.getenv("EVALUATION_TENANT_ID")

    if not value:
        raise RuntimeError(
            "EVALUATION_TENANT_ID is not set. Add the tenant UUID "
            "to evaluate against to your .env file."
        )

    return str(uuid.UUID(value))
