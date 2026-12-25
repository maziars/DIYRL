"""Serve upstream Dressage TITO on the Spark's SGLang v0.5.9 runtime."""

import argparse
import json as jsonlib
from pathlib import Path

import httpx
import uvicorn
from dressage.proxy.server import create_app
from dressage.proxy.sglang_client import SGLangRouterClient

from diyrl.generation.protocol import validate_generation
from diyrl.profiles import PROFILES, QWEN35


class GB10GenerationHTTP(httpx.AsyncClient):
    def __init__(self, *args, capture: Path | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture = capture

    async def post(self, url, *, json=None, **kwargs):
        if not httpx.URL(url).path.endswith("/generate") or json is None:
            return await super().post(url, json=json, **kwargs)

        # v0.5.9 can collapse selected logprobs when asked for token text.
        payload = {**json, "return_text_in_logprobs": False}
        response = await super().post(url, json=payload, **kwargs)
        if response.is_success and payload.get("return_logprob"):
            _check_reply(response, len(payload["input_ids"]))
            if self.capture is not None:
                with self.capture.open("a") as stream:
                    stream.write(jsonlib.dumps({"request": payload, "response": response.json()}) + "\n")
        return response


def _check_reply(response: httpx.Response, prompt_length: int) -> None:
    try:
        validate_generation(response.json(), prompt_length)
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise httpx.DecodingError(
            "SGLang returned unaligned token IDs, logprobs, or policy metadata",
            request=response.request,
        ) from exc


class GB10RouterClient(SGLangRouterClient):
    def __init__(self, router_url: str, *, timeout=None, **transport_options):
        self.http = GB10GenerationHTTP(timeout=timeout, trust_env=False, **transport_options)
        super().__init__(router_url, client=self.http)

    async def close(self) -> None:
        await self.http.aclose()


class LocalSGLangParsers:
    """Use the trainer image's SGLang parsers for every generation backend."""

    def __init__(self, client):
        from pydantic import TypeAdapter
        from sglang.srt.managers.io_struct import ParseFunctionCallReq

        self.client = client
        self.parse_request = TypeAdapter(ParseFunctionCallReq)

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def parse_function_call(self, text, *, tool_call_parser, tools, routing_key=None):
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        # The SGLang 0.5.9 route's normal FastAPI validation turns nested dicts into Tool objects.
        request = self.parse_request.validate_python(dict(text=text, tool_call_parser=tool_call_parser, tools=tools))
        normal, calls = FunctionCallParser(
            tools=request.tools, tool_call_parser=request.tool_call_parser,
        ).parse_non_stream(request.text)
        return {"normal_text": normal, "calls": [call.model_dump() for call in calls]}

    async def separate_reasoning(self, text, *, reasoning_parser, routing_key=None):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        reasoning, normal = ReasoningParser(model_type=reasoning_parser).parse_non_stream(text)
        return {"reasoning_text": reasoning, "text": normal}


def tito_app(
    router_url: str, client: SGLangRouterClient, checkpoint: str, *, local_parsers: bool = False,
    model: str = QWEN35, context_length: int | None = None,
    partial_rollout: bool = False, max_partial_rollout_preempts: int | None = None,
):
    from .timeline import verify_import

    verify_import()
    profile = PROFILES[model]
    tool_backend = "local" if local_parsers or profile.tool_call_type else "sglang_api"
    reasoning_backend = "local" if local_parsers and profile.reasoning_type else "sglang_api"
    if profile.use_sglang_parser_implementation:
        client = LocalSGLangParsers(client)
        tool_backend = reasoning_backend = "sglang_api"
    return create_app(
        sglang_router_url=router_url, sglang_client=client,
        tokenizer_path=checkpoint, token_build_mode="tito", tito_model=profile.tito_model,
        model_reasoning_type=profile.reasoning_type, model_tool_call_type=profile.tool_call_type,
        record_token_versions=True, context_window=context_length or profile.context_length,
        tool_call_parse_backend=tool_backend, reasoning_parse_backend=reasoning_backend,
        partial_rollout=partial_rollout, max_partial_rollout_preempts=max_partial_rollout_preempts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-url", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--local-parsers", action="store_true")
    parser.add_argument("--capture-native", type=Path)
    parser.add_argument("--model", choices=PROFILES, default=QWEN35)
    parser.add_argument("--context-length", type=int)
    args = parser.parse_args()
    client = GB10RouterClient(args.router_url, capture=args.capture_native)
    app = tito_app(
        args.router_url, client, args.checkpoint, local_parsers=args.local_parsers,
        model=args.model, context_length=args.context_length,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
