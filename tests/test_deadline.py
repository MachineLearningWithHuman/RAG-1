import asyncio

import pytest

from app.core.deadline import request_deadline


@pytest.mark.asyncio
async def test_request_deadline_expires():
    with pytest.raises(TimeoutError):
        async with request_deadline(0.1):
            await asyncio.sleep(1)


@pytest.mark.asyncio
async def test_request_completes_within_deadline():
    async with request_deadline(1):
        await asyncio.sleep(0.01)
