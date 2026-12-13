import json
import unittest

import httpx
from dressage.proxy.sglang_client import SGLangRouterClient

from diyrl.gb10.proxy import GB10GenerationHTTP


def generation_reply(logprobs: list) -> dict:
    return {
        "output_ids": [21, 22],
        "meta_info": {"prompt_tokens": 2, "weight_version": "7", "output_token_logprobs": logprobs},
    }


class GB10ProxyTest(unittest.IsolatedAsyncioTestCase):
    async def test_upstream_generation_preserves_ids_and_logprobs(self):
        def respond(request):
            self.assertEqual(request.url, httpx.URL("http://worker.local/generate"))
            self.assertEqual(request.headers["X-SMG-Routing-Key"], "episode-1")
            request_payload = json.loads(request.content)
            self.assertIs(request_payload["return_text_in_logprobs"], False)
            self.assertEqual(request_payload["input_ids"], [10, 11])
            self.assertEqual(request_payload["rid"], "generation-1")
            return httpx.Response(200, json=generation_reply([[-0.25, 21], [-0.5, 22]]))

        async with GB10GenerationHTTP(transport=httpx.MockTransport(respond)) as http:
            client = SGLangRouterClient("http://router.local", client=http)
            response = await client.generate(
                [10, 11], {"max_new_tokens": 2}, logprob_start_len=-1,
                routing_key="episode-1", request_id="generation-1", worker_url="http://worker.local",
            )
        self.assertEqual(response.output_ids, [21, 22])
        self.assertEqual(response.output_token_logprobs, [-0.25, -0.5])
        self.assertEqual(response.output_versions, ["7", "7"])

    async def test_rejects_bad_logprobs_before_upstream_normalization(self):
        for logprobs in ([[-0.25, 21]], [[-0.25, 21], [-0.5, 23]]):
            with self.subTest(logprobs=logprobs):
                transport = httpx.MockTransport(
                    lambda _: httpx.Response(200, json=generation_reply(logprobs))
                )
                async with GB10GenerationHTTP(transport=transport) as http:
                    client = SGLangRouterClient("http://router.local", client=http)
                    with self.assertRaises(httpx.DecodingError):
                        await client.generate([10, 11], {"max_new_tokens": 2}, logprob_start_len=-1)
