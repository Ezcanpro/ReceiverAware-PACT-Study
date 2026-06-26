from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from utils import load_dotenv

try:
    import torch
except ImportError:
    torch = None

if torch is None:
    def _no_grad():
        def decorator(fn):
            return fn
        return decorator
else:
    _no_grad = torch.no_grad

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None

try:
    from vllm import LLM, SamplingParams
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


def _ensure_pad_token(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})


def _approx_tokenize(text: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", text or "", flags=re.UNICODE)


class ModelWrapper:
    """
    Thin wrapper around a HuggingFace causal-LM (with optional vLLM backend).

    Supports:
      - Text generation via HF transformers (default)
      - Text generation via vLLM (--use_vllm)
    """

    def __init__(self, model_name: str, device, use_vllm: bool = False, args=None):
        load_dotenv()

        provider = getattr(args, "model_provider", None) or os.getenv("MODEL_PROVIDER", "hf")
        self.model_provider = provider.lower().replace("_", "-")
        self.model_name = model_name
        self.device = device
        self.use_vllm = use_vllm and _HAS_VLLM
        self.vllm_engine = None
        self.args = args

        if self.model_provider in {"openai", "api", "openai-compatible"}:
            self.model_name = (
                getattr(args, "openai_model", None)
                or os.getenv("OPENAI_MODEL")
                or model_name
            )
            self.base_url = (
                getattr(args, "openai_base_url", None)
                or os.getenv("OPENAI_BASE_URL")
                or ""
            ).rstrip("/")
            self.api_key = os.getenv(getattr(args, "openai_api_key_env", "OPENAI_API_KEY"))
            self.api_timeout = int(getattr(args, "api_timeout", 120))
            self.usage_records: List[Dict] = []
            if not self.base_url:
                raise RuntimeError("OPENAI_BASE_URL is required for OpenAI-compatible API mode.")
            if not self.api_key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAI-compatible API mode.")
            print(f"[OpenAI-compatible API] Using model={self.model_name}, base_url={self.base_url}")
            self.use_vllm = False
            self.tokenizer = None
            return

        if torch is None or AutoTokenizer is None or AutoModelForCausalLM is None:
            raise RuntimeError(
                "Local HF/vLLM mode requires torch and transformers. "
                "For API mode, set MODEL_PROVIDER=openai in .env or pass --model_provider openai."
            )

        if self.use_vllm:
            tp_size = max(1, int(getattr(args, "tensor_parallel_size", 1)))
            gpu_util = float(getattr(args, "gpu_memory_utilization", 0.9))
            max_model_len = getattr(args, "max_model_len", None)
            print(f"[vLLM] Loading {model_name} with tensor_parallel_size={tp_size}")
            llm_kwargs = dict(
                model=model_name,
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=gpu_util,
            )
            if max_model_len is not None:
                llm_kwargs["max_model_len"] = max_model_len
            self.vllm_engine = LLM(**llm_kwargs)
            # Store actual context limit for length guards downstream
            self._max_model_len = self.vllm_engine.llm_engine.model_config.max_model_len
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            _ensure_pad_token(self.tokenizer)
            return

        # ── HuggingFace path ──
        print(f"[HF] Loading {model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        _ensure_pad_token(self.tokenizer)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=(torch.bfloat16 if torch.cuda.is_available() else torch.float32),
        )
        if len(self.tokenizer) != self.model.get_input_embeddings().weight.shape[0]:
            self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(device).eval()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True

    # ── Prompt rendering ──────────────────────────────────────────────────

    def render_chat(self, messages: List[Dict], add_generation_prompt: bool = True,
                    tools: Optional[List[Dict]] = None,
                    enable_thinking: Optional[bool] = None) -> str:
        if self.model_provider in {"openai", "api", "openai-compatible"}:
            segments = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                segments.append(f"<|{role}|>\n{content}")
            if add_generation_prompt:
                segments.append("<|assistant|>")
            return "\n".join(segments)

        tpl = getattr(self.tokenizer, "chat_template", None)
        if tpl:
            kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
            if tools is not None:
                kwargs["tools"] = tools
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        # Fallback for models without a chat template
        segments = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            segments.append(f"<|{role}|>\n{content}")
        if add_generation_prompt:
            segments.append("<|assistant|>")
        return "\n".join(segments)

    def prepare_chat_batch(
        self,
        batch_messages: List[List[Dict]],
        add_generation_prompt: bool = True,
        tools: Optional[List[Dict]] = None,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[List[str]]]:
        prompts = [
            self.render_chat(msgs, add_generation_prompt=add_generation_prompt, tools=tools)
            for msgs in batch_messages
        ]
        if self.model_provider in {"openai", "api", "openai-compatible"}:
            tokens_batch = [_approx_tokenize(prompt) for prompt in prompts]
            return prompts, None, None, tokens_batch

        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        tokens_batch: List[List[str]] = []
        for i in range(len(prompts)):
            mask = attention_mask[i].bool()
            active_ids = input_ids[i][mask].tolist()
            tokens_batch.append(self.tokenizer.convert_ids_to_tokens(active_ids))
        return prompts, input_ids, attention_mask, tokens_batch

    # ── Text generation (HF) ──────────────────────────────────────────────

    @_no_grad()
    def generate_text_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
    ) -> List[str]:
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else 1.0,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        prompt_len = input_ids.shape[1]
        generated: List[str] = []
        for out in outputs:
            new_tokens = out[prompt_len:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            generated.append(text)
        return generated

    # ── Token counting ───────────────────────────────────────────────────

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in `text` using the loaded tokenizer."""
        if self.model_provider in {"openai", "api", "openai-compatible"}:
            return len(_approx_tokenize(text))
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    # ── Text generation (OpenAI-compatible API) ──────────────────────────

    def openai_generate_text_batch(
        self,
        batch_messages: List[List[Dict]],
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
    ) -> List[str]:
        outputs = []
        for messages in batch_messages:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_new_tokens,
                "chat_template_kwargs": {
                    "enable_thinking": False
                },
            }
            body = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.api_timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"API request failed with HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"API request failed: {exc}") from exc

            usage = data.get("usage")
            if usage:
                self.usage_records.append(usage)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"API response did not contain choices: {data}")
            message = choices[0].get("message", {})
            outputs.append(message.get("content", ""))
        return outputs

    # ── Text generation (vLLM) ───────────────────────────────────────────

    def vllm_generate_text_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
    ) -> List[str]:
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        results = self.vllm_engine.generate(prompts, sampling_params, use_tqdm=False)
        return [r.outputs[0].text for r in results]
