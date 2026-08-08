import unittest
from unittest.mock import MagicMock, patch

from polymarket import PolymarketClient, PolymarketGeoblockedError


def _make_response(status_code=200, json_data=None, text="", content_type="application/json"):
    response = MagicMock()
    response.status_code = status_code
    response.headers = {"Content-Type": content_type}
    response.text = text
    response.json.return_value = json_data if json_data is not None else {}
    response.raise_for_status = MagicMock()
    return response


class PolymarketClientTests(unittest.TestCase):
    def test_get_markets_success(self):
        client = PolymarketClient(session=MagicMock())
        client.session.get.return_value = _make_response(json_data=[{"slug": "eth-up"}])

        result = client.get_markets(limit=5)

        self.assertEqual(result, [{"slug": "eth-up"}])
        client.session.get.assert_called_once()

    def test_403_raises_geoblocked_error(self):
        client = PolymarketClient(session=MagicMock())
        client.session.get.return_value = _make_response(status_code=403, text="Forbidden")

        with self.assertRaises(PolymarketGeoblockedError):
            client.get_markets()

    def test_451_raises_geoblocked_error(self):
        client = PolymarketClient(session=MagicMock())
        client.session.get.return_value = _make_response(status_code=451, text="Unavailable")

        with self.assertRaises(PolymarketGeoblockedError):
            client.get_markets()

    def test_html_block_page_raises_geoblocked_error(self):
        client = PolymarketClient(session=MagicMock())
        client.session.get.return_value = _make_response(
            status_code=200,
            text="<html>You are accessing Polymarket from a restricted jurisdiction.</html>",
            content_type="text/html",
        )

        with self.assertRaises(PolymarketGeoblockedError):
            client.get_markets()

    def test_proxy_fallback_recovers_from_geoblock(self):
        client = PolymarketClient(session=MagicMock(), proxy="http://proxy.example:8080")
        blocked = _make_response(status_code=403, text="Forbidden")
        recovered = _make_response(json_data=[{"slug": "eth-up"}])
        client.session.get.side_effect = [blocked, recovered]

        result = client.get_markets()

        self.assertEqual(result, [{"slug": "eth-up"}])
        self.assertEqual(client.session.get.call_count, 2)
        _, kwargs = client.session.get.call_args
        self.assertEqual(
            kwargs["proxies"], {"https": "http://proxy.example:8080", "http": "http://proxy.example:8080"}
        )

    def test_proxy_still_blocked_raises(self):
        client = PolymarketClient(session=MagicMock(), proxy="http://proxy.example:8080")
        blocked = _make_response(status_code=403, text="Forbidden")
        client.session.get.side_effect = [blocked, blocked]

        with self.assertRaises(PolymarketGeoblockedError):
            client.get_markets()

    def test_env_var_proxy_used_by_default(self):
        with patch.dict("os.environ", {"POLYMARKET_PROXY": "http://envproxy.example:9090"}):
            client = PolymarketClient(session=MagicMock())
            self.assertEqual(client.proxy, "http://envproxy.example:9090")


if __name__ == "__main__":
    unittest.main()
