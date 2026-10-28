from httpx import AsyncClient


async def test_capabilities_requires_internal_api_key(client: AsyncClient) -> None:
    response = await client.get("/api/v1/system/capabilities")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert response.json()["success"] is False


async def test_capabilities_returns_v1_envelope(client: AsyncClient) -> None:
    request_id = "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341"
    response = await client.get(
        "/api/v1/system/capabilities",
        headers={
            "Authorization": "Bearer test-internal-key",
            "X-Request-ID": request_id,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["error"] is None
    assert payload["metadata"]["request_id"] == request_id
    assert payload["data"]["api_version"] == "v1"
    assert [item["skill"] for item in payload["data"]["skills"]] == [
        "reading",
        "listening",
        "writing",
        "speaking",
            "vocabulary",
    ]
    assert payload["data"]["provider"] == "gemini"
    assert payload["data"]["default_text_model"] == "test-model"
    assert payload["data"]["text_models"][0] == "test-model"
