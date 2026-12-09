from __future__ import annotations

import copy
import gc
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor


SUPPORTING_PROMPT = """Look at the image.
Original question is: {original_question}
Write one easier question about a clearly visible fact that helps answer the original question.Output one complete question only. End it with a question mark."""

EQUIVALENT_PROMPT = """Look at the image.
Original question: {original_question}
Rewrite the original question in simpler words while asking about exactly the same visual fact.Output only one complete question ending with a question mark."""


def _is_oom(error: BaseException) -> bool:
    text = str(error).lower()
    return isinstance(error, torch.OutOfMemoryError) or "cuda out of memory" in text


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


class VECTTA:
    """Per-instance QEE, IEC, CEC, and single-image greedy prediction."""

    def __init__(self, config: dict, device: str):
        self.config = copy.deepcopy(config)
        self.device = torch.device(device)
        self.backend = str(config["backend"]).lower()
        self.qee = config["qee"]
        self.iec = config["iec"]
        self.cec = config["cec"]
        self.generation = config["generation"]
        self.seed = int(config.get("seed", 3407))
        self.rng = random.Random(self.seed)
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.model_path = str(Path(config["model_path"]).expanduser())
        self.dtype = self._resolve_dtype(config.get("precision", "bf16"))
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = self._load_backbone()
        self._install_lora()
        self._initial_adapter = {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }

    @staticmethod
    def _resolve_dtype(name: str):
        name = str(name).lower()
        if name in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if name in {"fp16", "float16"}:
            return torch.float16
        if name in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported precision: {name}")

    def _load_backbone(self):
        kwargs = {"torch_dtype": self.dtype, "trust_remote_code": True}
        attention = self.config.get("attn_implementation")
        if attention:
            kwargs["attn_implementation"] = attention
        if self.backend == "smolvlm2":
            model = AutoModelForImageTextToText.from_pretrained(self.model_path, **kwargs)
        elif self.backend == "qwen3_vl":
            import transformers

            model_class = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
            if model_class is None:
                raise ImportError("Qwen3-VL requires a Transformers release that provides Qwen3VLForConditionalGeneration.")
            model = model_class.from_pretrained(self.model_path, **kwargs)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        model.to(self.device)
        model.eval()
        return model

    def _install_lora(self):
        cfg = self.config["lora"]
        peft_config = LoraConfig(
            r=int(cfg["rank"]), lora_alpha=int(cfg["alpha"]),
            lora_dropout=float(cfg.get("dropout", 0.05)),
            target_modules=self._lora_target_modules(),
            bias=str(cfg.get("bias", "none")), task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, peft_config)
        self.model.to(self.device)
        trainable = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        print(f"VECTTA trainable LoRA parameters: {trainable:,}", flush=True)

    def _lora_target_modules(self):
        """Select complete attention projections without adapting other linear layers."""
        language_projections = {"q_proj", "k_proj", "v_proj", "o_proj"}
        if self.backend == "smolvlm2":
            vision_projections = {"q_proj", "k_proj", "v_proj", "out_proj"}
        elif self.backend == "qwen3_vl":
            # The vision backbone stores Q/K/V in a single fused linear module.
            vision_projections = {"qkv", "proj"}
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        expected = language_projections | vision_projections
        requested = set(self.config["lora"].get("target_modules", expected))
        if requested != expected:
            raise ValueError(f"LoRA target_modules must cover exactly {sorted(expected)} for {self.backend}.")
        targets = []
        found = {"vision": 0, "language": 0}
        for name, module in self.model.named_modules():
            parts = name.split(".")
            if parts[-1] not in {"self_attn", "attn"}:
                continue
            if {"vision_model", "visual"}.intersection(parts):
                group, projections = "vision", vision_projections
            elif {"text_model", "language_model"}.intersection(parts):
                group, projections = "language", language_projections
            else:
                continue
            for projection in sorted(projections):
                if not isinstance(getattr(module, projection, None), torch.nn.Linear):
                    raise ValueError(f"Expected an attention linear projection at {name}.{projection}.")
                targets.append(f"{name}.{projection}")
            found[group] += 1
        if not all(found.values()):
            raise ValueError("Could not locate both vision and language attention modules for LoRA.")
        return targets

    def _reset_adapter(self):
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if name in self._initial_adapter:
                    parameter.copy_(self._initial_adapter[name].to(parameter.device))
                    parameter.grad = None

    def _clear_memory(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _model_dtype(self):
        for parameter in self.model.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return self.dtype

    def _cast_inputs(self, inputs):
        dtype = self._model_dtype()
        for key, value in list(inputs.items()):
            if torch.is_tensor(value):
                value = value.to(self.device)
                if value.is_floating_point() and value.dtype != dtype:
                    value = value.to(dtype=dtype)
                inputs[key] = value
        return inputs

    def _chat_text(self, question: str, include_image: bool = True, answer: str | None = None):
        # Use each checkpoint's own template for both generation and teacher forcing.
        content = ([{"type": "image"}] if include_image else []) + [{"type": "text", "text": question.strip()}]
        messages = [{"role": "user", "content": content}]
        if answer is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer.strip()}]})
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)

    def _prepare_batch(self, texts: list[str], images: list[Image.Image] | None, padding: bool = True):
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
        kwargs = {"text": texts, "return_tensors": "pt", "padding": padding}
        if images:
            kwargs["images"] = images if self.backend == "qwen3_vl" else [[image] for image in images]
        inputs = self.processor(**kwargs)
        inputs.pop("token_type_ids", None)
        return self._cast_inputs(inputs)

    def _generate(self, questions: list[str], images: list[Image.Image] | None, *, do_sample=False, max_new_tokens=128):
        include_image = images is not None
        prompts = [self._chat_text(question, include_image=include_image) for question in questions]
        inputs = self._prepare_batch(prompts, images)
        kwargs = {"max_new_tokens": int(max_new_tokens), "do_sample": bool(do_sample),
                  "num_beams": 1, "num_return_sequences": 1, "return_dict_in_generate": False, "use_cache": True}
        if do_sample:
            kwargs["temperature"] = float(self.qee.get("temperature", 0.7))
        try:
            with torch.inference_mode():
                generated = self.model.generate(**inputs, **kwargs)
            prompt_width = int(inputs["input_ids"].shape[1])
            return [text.strip() for text in self.processor.batch_decode(generated[:, prompt_width:].cpu(), skip_special_tokens=True)]
        finally:
            del inputs

    @staticmethod
    def _clean_question(text: str):
        text = _normalize_space(text.replace("<|im_start|>", "").replace("<end_of_utterance>", ""))
        text = re.sub(r"^(?:question|q|assistant)\s*[:：-]\s*", "", text, flags=re.I)
        if "?" in text:
            text = text[: text.index("?") + 1]
        return text.strip(' "\'')

    @staticmethod
    def _clean_answer(text: str):
        text = _normalize_space(text.replace("<|im_start|>", "").replace("<end_of_utterance>", ""))
        return re.sub(r"^(?:final answer|answer|assistant)\s*[:：-]\s*", "", text, flags=re.I).strip(' "\'')

    def _weak_image(self, image: Image.Image, seed: int):
        """Photometric perturbations preserve image size and spatial content."""
        rng = random.Random(seed)
        image = image.convert("RGB")
        if rng.randrange(2) == 0:
            image = ImageEnhance.Brightness(image).enhance(1.0 + rng.uniform(-0.04, 0.04))
            return ImageEnhance.Contrast(image).enhance(1.0 + rng.uniform(-0.04, 0.04))
        gamma = rng.uniform(0.96, 1.04)
        table = [round(255 * ((value / 255) ** gamma)) for value in range(256)]
        return image.point(table * 3)

    @staticmethod
    def _black_image(image: Image.Image):
        return Image.new("RGB", image.size, color=(0, 0, 0))

    def _question_prompt(self, role: str, original_question: str):
        if role == "supporting":
            return SUPPORTING_PROMPT.format(original_question=original_question)
        if role == "equivalent":
            return EQUIVALENT_PROMPT.format(original_question=original_question)
        raise ValueError(f"Unsupported auxiliary question role: {role}")

    def _answer_prompt(self, question: str):
        return f"{question}\nGive only the concise final answer based on the image. Do not explain."

    def _qee_answer(self, question: str, image: Image.Image, *, prior: bool = False):
        prompt = (f"{question}\nGive only the most likely concise answer. Do not explain."
                  if prior else self._answer_prompt(question))
        token_limit = int(self.qee.get("prior_probe_max_new_tokens", 32) if prior
                          else self.qee["answer_max_new_tokens"])
        answer = self._clean_answer(self._generate(
            [prompt], [image], do_sample=prior, max_new_tokens=token_limit,
        )[0])
        if not answer:
            raise RuntimeError("QEE generated an empty pseudo-answer.")
        return answer

    def build_qee(self, image: Image.Image, original_question: str):
        if int(self.qee.get("num_pairs", 5)) != 5:
            raise ValueError("QEE requires the five fixed supervision roles.")
        if not original_question.strip():
            raise ValueError("QEE requires a non-empty original question.")
        records = []
        # Frozen-model QEE: one original, one supporting, and one equivalent QA.
        # Each answer is decoded independently under the original image.
        for role in ("original", "supporting", "equivalent"):
            question = original_question
            if role != "original":
                raw = self._generate(
                    [self._question_prompt(role, original_question)], [image],
                    do_sample=True, max_new_tokens=int(self.qee["question_max_new_tokens"]),
                )[0]
                question = self._clean_question(raw)
                if not question:
                    raise RuntimeError(f"QEE generated an empty {role} question.")
            answer = self._qee_answer(question, image)
            records.append({"question": question, "answer": answer, "image": image,
                            "role": role, "image_mode": "original"})

        original_answer = records[0]["answer"]
        records.append({"question": original_question, "answer": original_answer,
                        "image": self._weak_image(image, self.rng.getrandbits(63)),
                        "role": "weak_image", "image_mode": "weak"})
        probe = self._qee_answer(original_question, self._black_image(image), prior=True)
        prior_question = (f"Someone proposed {probe} without seeing the image. "
                          f"Verify the answer from the image: {original_question}")
        records.append({"question": prior_question, "answer": original_answer, "image": image,
                        "role": "language_prior", "image_mode": "original"})
        print(f"QEE pairs: {[(item['role'], item['image_mode']) for item in records]}", flush=True)
        return records

    def _training_inputs(self, records: list[dict]):
        prompts = [self._chat_text(item["question"], include_image=True) for item in records]
        texts = [self._chat_text(item["question"], include_image=True, answer=item["answer"]) for item in records]
        images = [item["image"] for item in records]
        full = self._prepare_batch(texts, images)
        prompt = self._prepare_batch(prompts, images)
        labels = full["input_ids"].clone()
        full_mask = full.get("attention_mask", torch.ones_like(labels))
        prompt_lengths = prompt.get("attention_mask", torch.ones_like(prompt["input_ids"])).sum(dim=1).to(labels.device)
        nonpad_rank = full_mask.cumsum(dim=1)
        labels = labels.masked_fill((full_mask != 0) & (nonpad_rank <= prompt_lengths[:, None]), -100)
        labels = labels.masked_fill(full_mask == 0, -100)
        full["labels"] = labels
        return full

    def _token_ce_logits(self, records: list[dict]):
        inputs = self._training_inputs(records)
        labels = inputs.pop("labels")
        outputs = self.model(**inputs, use_cache=False, return_dict=True)
        logits = outputs.logits[..., :-1, :].contiguous()
        shifted = labels[..., 1:].contiguous()
        mask = shifted.ne(-100)
        losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), shifted.reshape(-1),
                                 ignore_index=-100, reduction="none").reshape_as(shifted)
        ce = (losses * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return ce, logits, mask

    def _consistency_kl(self, clean_logits, weak_logits, clean_mask, weak_mask):
        if clean_logits.shape[0] != weak_logits.shape[0]:
            raise ValueError("IEC paired views must have the same batch size.")
        divergences = []
        for clean, weak, clean_keep, weak_keep in zip(clean_logits, weak_logits, clean_mask, weak_mask):
            # Align answer positions, not padded sequence offsets or image-token positions.
            clean = clean[clean_keep].float()
            weak = weak[weak_keep].float()
            if clean.shape != weak.shape or clean.shape[0] == 0:
                raise ValueError("IEC paired views must contain the same non-empty answer-token sequence.")
            clean_log = F.log_softmax(clean, dim=-1)
            weak_log = F.log_softmax(weak, dim=-1)
            clean_to_weak = F.kl_div(weak_log, clean_log.detach(), reduction="none", log_target=True).sum(dim=-1)
            weak_to_clean = F.kl_div(clean_log, weak_log.detach(), reduction="none", log_target=True).sum(dim=-1)
            divergences.append(0.5 * (clean_to_weak + weak_to_clean).mean())
        return torch.stack(divergences).mean()

    def _steps(self, cfg: dict):
        if str(cfg.get("step_schedule", "steps")) != "steps":
            raise ValueError("Adaptation uses a fixed optimizer-step schedule; set step_schedule to 'steps'.")
        steps = int(cfg.get("num_steps", 5))
        if steps < 1:
            raise ValueError("Each adaptation stage must perform at least one update.")
        return steps

    @staticmethod
    def _micro_batch_sizes(batch_size: int, effective_batch_size: int):
        sizes, remaining = [], max(1, int(effective_batch_size))
        while remaining > 0:
            size = min(max(1, int(batch_size)), remaining)
            sizes.append(size)
            remaining -= size
        return sizes

    def _iec_micro_loss(self, batch: list[dict]):
        clean_ce, clean_logits, clean_mask = self._token_ce_logits(batch)
        # Every bank entry, including QEE's fixed weak image, gets a fresh weak view.
        weak = [{**item, "image": self._weak_image(item["image"], self.rng.getrandbits(63))}
                for item in batch]
        weak_ce, weak_logits, weak_mask = self._token_ce_logits(weak)
        kl = self._consistency_kl(clean_logits, weak_logits, clean_mask, weak_mask)
        loss = (clean_ce.mean()
                + float(self.iec.get("weak_ce_weight", 0.5)) * weak_ce.mean()
                + float(self.iec.get("kl_weight", 0.1)) * kl)
        return loss, float(clean_ce.mean().detach()), float(weak_ce.mean().detach()), float(kl.detach())

    def _cec_micro_loss(self, positive: list[dict]):
        counterfactual = [{**item, "image": self._black_image(item["image"])} for item in positive]
        positive_ce, _, _ = self._token_ce_logits(positive)
        counterfactual_ce, _, _ = self._token_ce_logits(counterfactual)
        # Paper objective: softplus(-Delta), Delta = CE(black) - CE(associated).
        # Positive CE is a diagnostic here, not an additional fitting objective.
        rank_loss = F.softplus(positive_ce - counterfactual_ce).mean()
        loss = rank_loss
        return (loss, float(rank_loss.detach()), float(positive_ce.mean().detach()),
                float((counterfactual_ce - positive_ce).mean().detach()))

    def run_iec(self, records: list[dict]):
        cfg = self.iec
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=float(cfg["learning_rate"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
        batch_size = min(int(cfg.get("batch_size", len(records))), len(records))
        effective_batch_size = len(records)
        steps, cursor = self._steps(cfg), 0
        self.model.train()
        for step in range(steps):
            augmentation_state = self.rng.getstate()
            while True:
                step_start = cursor
                raw_loss = loss = None
                optimizer.zero_grad(set_to_none=True)
                try:
                    total_loss = base_total = weak_total = kl_total = 0.0
                    for micro_size in self._micro_batch_sizes(batch_size, effective_batch_size):
                        batch = [records[(cursor + offset) % len(records)] for offset in range(micro_size)]
                        cursor += micro_size
                        with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
                            raw_loss, base_value, weak_value, kl_value = self._iec_micro_loss(batch)
                            loss = raw_loss * (micro_size / effective_batch_size)
                        loss.backward()
                        total_loss += float(loss.detach())
                        base_total += base_value * (micro_size / effective_batch_size)
                        weak_total += weak_value * (micro_size / effective_batch_size)
                        kl_total += kl_value * (micro_size / effective_batch_size)
                        del loss, raw_loss
                    torch.nn.utils.clip_grad_norm_(parameters, float(cfg.get("max_grad_norm", 1.0)))
                    optimizer.step()
                    print(f"IEC step {step + 1}/{steps}, batch_size={batch_size}, loss={total_loss:.4f}, "
                          f"base_ce={base_total:.4f}, weak_ce={weak_total:.4f}, "
                          f"kl={kl_total:.4f}", flush=True)
                    break
                except Exception as error:
                    if not _is_oom(error):
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    raw_loss = loss = None
                    self._clear_memory()
                    if batch_size == 1:
                        raise RuntimeError("IEC cannot complete its required updates: batch_size=1 OOM.") from error
                    self.rng.setstate(augmentation_state)
                    batch_size = max(1, batch_size // 2)
                    cursor = step_start
                    print(f"IEC CUDA OOM; retrying with batch_size={batch_size}.", flush=True)
        self.model.eval()

    def run_cec(self, records: list[dict]):
        cfg = self.cec
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=float(cfg["learning_rate"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
        batch_size = min(int(cfg.get("batch_size", len(records))), len(records))
        effective_batch_size = len(records)
        steps, cursor = self._steps(cfg), 0
        self.model.train()
        for step in range(steps):
            while True:
                step_start = cursor
                raw_loss = loss = None
                optimizer.zero_grad(set_to_none=True)
                try:
                    total_loss = rank_total = positive_total = gap_total = 0.0
                    for micro_size in self._micro_batch_sizes(batch_size, effective_batch_size):
                        positive = [records[(cursor + offset) % len(records)] for offset in range(micro_size)]
                        cursor += micro_size
                        with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
                            raw_loss, rank_value, positive_value, gap_value = self._cec_micro_loss(positive)
                            loss = raw_loss * (micro_size / effective_batch_size)
                        loss.backward()
                        total_loss += float(loss.detach())
                        rank_total += rank_value * (micro_size / effective_batch_size)
                        positive_total += positive_value * (micro_size / effective_batch_size)
                        gap_total += gap_value * (micro_size / effective_batch_size)
                        del loss, raw_loss
                    torch.nn.utils.clip_grad_norm_(parameters, float(cfg.get("max_grad_norm", 1.0)))
                    optimizer.step()
                    print(f"CEC step {step + 1}/{steps}, batch_size={batch_size}, loss={total_loss:.4f}, "
                          f"rank_loss={rank_total:.4f}, positive_ce={positive_total:.4f}, "
                          f"gap={gap_total:.4f}", flush=True)
                    break
                except Exception as error:
                    if not _is_oom(error):
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    raw_loss = loss = None
                    self._clear_memory()
                    if batch_size == 1:
                        raise RuntimeError("CEC cannot complete its required updates: batch_size=1 OOM.") from error
                    batch_size = max(1, batch_size // 2)
                    cursor = step_start
                    print(f"CEC CUDA OOM; retrying with batch_size={batch_size}.", flush=True)
        self.model.eval()

    def answer(self, image: Image.Image, question: str):
        self.model.eval()
        return self._generate(
            [question], [image], do_sample=False,
            max_new_tokens=int(self.generation.get("max_new_tokens", 1024)),
        )[0]

    def predict(self, image: Image.Image, question: str):
        self._reset_adapter()
        self.model.eval()
        try:
            records = self.build_qee(image, question)
            self.run_iec(records)
            self.run_cec(records)
            return self.answer(image, question)
        finally:
            self._reset_adapter()
            self.model.eval()
            self._clear_memory()
