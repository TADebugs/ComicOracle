from unittest.mock import MagicMock

from src.ingestion.marvel_client import MarvelAPIError, MarvelClient


def _fake_response(status_code, json_data):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = json_data
    response.raise_for_status.return_value = None
    return response


def test_get_characters_sends_auth_params_and_parses_response():
    session = MagicMock()
    session.get.return_value = _fake_response(
        200, {"data": {"results": [{"id": 1, "name": "Iron Man"}]}}
    )
    client = MarvelClient(public_key="pub", private_key="priv", session=session)

    result = client.get_characters(limit=10, offset=0)

    assert result["data"]["results"][0]["name"] == "Iron Man"
    called_params = session.get.call_args.kwargs["params"]
    assert called_params["apikey"] == "pub"
    assert "hash" in called_params
    assert called_params["limit"] == 10


def test_get_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    session = MagicMock()
    session.get.side_effect = [
        _fake_response(429, {}),
        _fake_response(200, {"data": {"results": []}}),
    ]
    client = MarvelClient(public_key="pub", private_key="priv", session=session)

    result = client.get_characters()

    assert result == {"data": {"results": []}}
    assert session.get.call_count == 2


def test_get_raises_after_max_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    session = MagicMock()
    session.get.return_value = _fake_response(500, {})
    client = MarvelClient(public_key="pub", private_key="priv", session=session)

    try:
        client.get_characters()
        assert False, "expected MarvelAPIError"
    except MarvelAPIError:
        pass


def test_fetch_characters_paginates_until_limit_reached():
    session = MagicMock()
    session.get.side_effect = [
        _fake_response(
            200, {"data": {"results": [{"id": i, "name": f"Hero {i}"} for i in range(100)]}}
        ),
        _fake_response(
            200, {"data": {"results": [{"id": i, "name": f"Hero {i}"} for i in range(100, 150)]}}
        ),
    ]
    client = MarvelClient(public_key="pub", private_key="priv", session=session)

    characters = client.fetch_characters(total_limit=150)

    assert len(characters) == 150
    assert session.get.call_count == 2
