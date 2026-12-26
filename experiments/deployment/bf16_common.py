BF16_MEM_SAFE_V2 = True
"""Deployment 35B BF16 LoRA policy + Qwen3-0.6B GATES judge + open-ended tool-inventory scoring.

BF16_MEM_SAFE_V2: non-reentrant gradient checkpointing (mathematically identical; skipped in model.eval()
during rollout and no-grad logprob passes) plus conservative per-device max_memory caps (56/40/30 GiB for
2/3/4 devices) to avoid activation-memory OOM on 144 GiB DCUs. Does not alter objective or hyperparameters.
"""
"""Shared 35B BF16 LoRA policy + Qwen3-0.6B judge + open-ended tool-inventory environment (v3)."""
import sys, os, json, math, re, time, hashlib, random
from pathlib import Path
from statistics import fmean

# Ensure /deps/runtime (transformers 5.27.1 with qwen4_moe support) is first and purge any
# transformers submodules preloaded from system site-packages (e.g. via torch/HSA plugins).
if os.path.isdir("/deps/runtime"):
    while "/deps/runtime" in sys.path:
        sys.path.remove("/deps/runtime")
    sys.path.insert(0, "/deps/runtime")
    for _k in [k for k in list(sys.modules) if k == "transformers" or k.startswith("transformers.")]:
        _f = getattr(sys.modules[_k], "__file__", "") or ""
        if "/deps/runtime/" not in _f:
            del sys.modules[_k]

sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
import torch.nn as nn
import torch.nn.functional as F
import urllib.request, urllib.error
from transformers import AutoModelForMultimodalLM, AutoTokenizer, AutoModelForCausalLM

# Resilient relay transport: write node-local NVMe mirror (/exp-results) first, then PUT with retry up to 25 min.
_ORIG_URLOPEN = urllib.request.urlopen
def _resilient_urlopen(req, timeout=300, *args, **kwargs):
    url = req.get_full_url() if hasattr(req, "get_full_url") else str(req)
    if "wttrsi-relay-svc" not in url:
        return _ORIG_URLOPEN(req, timeout=timeout, *args, **kwargs)
    rel = url.split("wttrsi-relay-svc:18888/", 1)[-1].split("?", 1)[0].lstrip("/") if "wttrsi-relay-svc:18888/" in url else ""
    method = "GET" if isinstance(req, str) else req.get_method()
    if rel and method in ("PUT", "POST") and os.path.isdir("/exp-results"):
        try:
            dst = os.path.join("/exp-results", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(req.data or b"")
            os.replace(tmp, dst)
        except Exception as _e:
            print("LOCAL_MIRROR_WARN", repr(_e)[:120], flush=True)
    t0 = time.monotonic()
    attempt = 0
    while True:
        attempt += 1
        try:
            return _ORIG_URLOPEN(req, timeout=min(timeout, 300), *args, **kwargs)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if time.monotonic() - t0 > 1500:
                raise
            print(f"RELAY_RETRY attempt={attempt} code={e.code} url={rel[:50]}", flush=True)
            time.sleep(5)
        except Exception as e:
            if time.monotonic() - t0 > 1500:
                raise
            if attempt % 6 == 1:
                print(f"RELAY_RETRY attempt={attempt} err={repr(e)[:80]} url={rel[:50]}", flush=True)
            time.sleep(5)
urllib.request.urlopen = _resilient_urlopen

from wttrsi.benchmark import load_benchmark
from wttrsi.scorer import GATESConfig, score, critical_aggregate
from wttrsi import shapley
from toolinv_env import (build_episode, tool_response, grade_turn2, extract_json,
                         gold_turn1_text, gold_turn2_text, RULE_TEXT)

POLICY_RULE = ("Fill each inventory request by its exact SKU. Availability is the stock field returned by "
               "check_stock ONLY (never in_transit or reserved). Respect the shared SHIPMENT_BUDGET and the "
               "priority-budget rule: sort by prio ascending then numeric id ascending, allocate min(requested, stock, R) "
               "and subtract from remaining budget R.")
EOS_IDS = None

def get_eos_ids(tok):
    ids = []
    for t in ("<|im_end|>", "<|endoftext|>", tok.eos_token):
        if t is not None:
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and isinstance(tid, int) and tid >= 0:
                ids.append(tid)
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return sorted(set(ids))

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.a = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x):
        base_out = self.base(x)
        xa = F.linear(x.to(self.a.dtype), self.a)
        return base_out + F.linear(xa, self.b).to(base_out.dtype) * self.scale

class Policy:
    def __init__(self, n_dcu=2, r=8, alpha=16):
        self.n_dcu = n_dcu
        self.gen_bs = int(os.environ.get("GEN_BS", "4" if n_dcu == 1 else "16"))
        torch.set_num_threads(8)
        self.tok = AutoTokenizer.from_pretrained("/model/bf16/tokenizer-compat", local_files_only=True, trust_remote_code=False)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.eos_ids = get_eos_ids(self.tok)
        per_card = {2: "56GiB", 3: "40GiB", 4: "30GiB"}.get(n_dcu, f"{int(110/n_dcu)}GiB")
        max_mem = {i: per_card for i in range(n_dcu)}
        # Disable HF caching_allocator_warmup: it pre-allocates multi-GiB fp16 dummy blocks based on
        # free/total device memory heuristics and can trigger hipErrorOutOfMemory on DCU. It only warms
        # the allocator and touches no model weights, so skipping it is numerically a pure no-op.
        try:
            import transformers.modeling_utils as _mu
            if hasattr(_mu, "caching_allocator_warmup"):
                _mu.caching_allocator_warmup = lambda *a, **k: None
        except Exception as _we:
            print("WARMUP_PATCH_WARN", repr(_we)[:120], flush=True)
        t0 = time.monotonic()
        if n_dcu == 1:
            self.model = AutoModelForMultimodalLM.from_pretrained(
                "/model/bf16", local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, use_kernels=False, experts_implementation="eager",
            )
        else:
            self.model = AutoModelForMultimodalLM.from_pretrained(
                "/model/bf16", local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
                device_map="balanced", max_memory=max_mem, use_kernels=False, experts_implementation="eager",
            )
        self.model.config.use_cache = False
        self.model.requires_grad_(False)
        # Non-reentrant gradient checkpointing saves activation memory during training (training=True)
        # and is automatically bypassed in model.eval() for generation / no-grad logprobs.
        # Recomputed forward uses identical inputs and ops -> identical math.
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            self.model.enable_input_require_grads()
        except Exception:
            pass
        self.lora_names = []
        for n, m in list(self.model.named_modules()):
            if isinstance(m, nn.Linear) and (n.endswith("self_attn.q_proj") or n.endswith("self_attn.v_proj")):
                parent_name, child = n.rsplit(".", 1)
                parent = self.model.get_submodule(parent_name)
                setattr(parent, child, LoRALinear(m, r=r, alpha=alpha))
                self.lora_names.append(n)
        self.lora_params = []
        for n, m in self.model.named_modules():
            if isinstance(m, LoRALinear):
                m.a.requires_grad_(True)
                m.b.requires_grad_(True)
                self.lora_params.extend([m.a, m.b])
        n_train = sum(1 for p in self.model.parameters() if p.requires_grad)
        assert n_train == len(self.lora_params), (n_train, len(self.lora_params))
        self.model.eval()
        if os.environ.get("USE_FAST_MOE", "1") == "1":
            try:
                import fast_moe
                n_moe = fast_moe.patch_experts_inplace(self.model)
                print("FAST_MOE_PATCHED", n_moe, flush=True)
            except Exception as _fe:
                print("FAST_MOE_WARN", repr(_fe)[:150], flush=True)
        self.load_seconds = time.monotonic() - t0
        self.input_device = self.model.get_input_embeddings().weight.device
        print("POLICY_LOADED", round(self.load_seconds, 2), "n_dcu", n_dcu, "lora_modules", len(self.lora_names),
              "lora_params", sum(p.numel() for p in self.lora_params), flush=True)

    def get_lora(self):
        return {name: p.detach().float().cpu().clone() for name, p in self._named_lora()}

    def set_lora(self, state):
        with torch.no_grad():
            for name, p in self._named_lora():
                p.data.copy_(state[name].to(p.device, dtype=p.dtype))

    def _named_lora(self):
        out = []
        for n, m in self.model.named_modules():
            if isinstance(m, LoRALinear):
                out.append((n + ".a", m.a))
                out.append((n + ".b", m.b))
        return out

    def prompt_text(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def rollout_batch(self, eps, max_new1=72, max_new2=170, temperature=0.8, top_p=0.95, seed=None):
        """Two-turn tool-interaction rollouts for a list of environment episodes."""
        if seed is not None:
            torch.manual_seed(seed)
        m1 = [[{"role": "user", "content": e["prompt"]}] for e in eps]
        o1 = self.generate_batch(m1, max_new=max_new1, temperature=temperature, top_p=top_p, seed=seed)
        m2, t2_texts, metas = [], [], []
        p1s, p2s = [], []
        for e, o in zip(eps, o1):
            msg2, ids_q, et = tool_response(e, o["text"])
            metas.append((ids_q, et, msg2))
            m2.append([{"role": "user", "content": e["prompt"]}, {"role": "assistant", "content": o["text"]}, {"role": "user", "content": msg2}])
            p1s.append(self.prompt_text(m1[len(p1s)]))
            p2s.append(self.prompt_text(m2[-1]))
        o2 = self.generate_batch(m2, max_new=max_new2, temperature=temperature, top_p=top_p,
                                 seed=(None if seed is None else seed + 1))
        out = []
        for e, a1, a2, (ids_q, et, msg2), p1, p2 in zip(eps, o1, o2, metas, p1s, p2s):
            g = grade_turn2(e, a1["text"], a2["text"], ids_q)
            out.append({"a1": a1["text"], "a2": a2["text"], "grade": g, "msg2": msg2,
                        "p1": p1, "p2": p2, "comp1": a1["text"], "comp2": a2["text"],
                        "n_tok1": len(a1["ids"]), "n_tok2": len(a2["ids"])})
        return out

    @torch.no_grad()
    def generate_batch(self, messages_list, max_new=128, temperature=0.0, top_p=0.95, seed=None):
        # Micro-batch generation to bound KV-cache and prefill activation memory on 144 GiB DCUs.
        # Chunk size self.gen_bs is frozen per n_dcu and recorded in run configs.
        out = []
        for c0 in range(0, len(messages_list), self.gen_bs):
            sub = messages_list[c0:c0 + self.gen_bs]
            texts = [self.prompt_text(m) for m in sub]
            enc = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(self.input_device) for k, v in enc.items()}
            plen = enc["input_ids"].shape[1]
            kw = dict(max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_ids, use_cache=True)
            if temperature and temperature > 0:
                kw.update(do_sample=True, temperature=temperature, top_p=top_p)
                if seed is not None:
                    torch.manual_seed(seed + c0)
            else:
                kw.update(do_sample=False)
            self.model.eval()
            self.model.config.use_cache = True
            g = self.model.generate(**enc, **kw)
            for i in range(len(texts)):
                ids = g[i][plen:].tolist()
                for e in self.eos_ids:
                    if e in ids:
                        ids = ids[:ids.index(e)]
                out.append({"text": self.tok.decode(ids, skip_special_tokens=True).strip(), "ids": ids})
            del g, enc
        return out

    def seq_logprobs(self, prompt_texts, completions, training=True):
        """Per-token logprobs (with grad enabled) for each completion (plus <|im_end|>) given prompt."""
        full_ids, p_lens = [], []
        comp_token_lists = []
        for pt, comp in zip(prompt_texts, completions):
            pi = self.tok.encode(pt, add_special_tokens=False)
            ci = self.tok.encode(comp + "<|im_end|>", add_special_tokens=False)
            full_ids.append(pi + ci)
            p_lens.append(len(pi))
            comp_token_lists.append(ci)
        B = len(full_ids)
        mx = max(len(x) for x in full_ids)
        input_ids = torch.full((B, mx), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((B, mx), dtype=torch.long)
        for i, ids in enumerate(full_ids):
            L = len(ids)
            input_ids[i, mx - L:] = torch.tensor(ids, dtype=torch.long)
            attn[i, mx - L:] = 1
        pos_ids = (attn.cumsum(-1) - 1).clamp(min=0)
        input_ids = input_ids.to(self.input_device)
        attn = attn.to(self.input_device)
        pos_ids = pos_ids.to(self.input_device)
        self.model.train(training)
        self.model.config.use_cache = False
        hs = self._last_hidden(input_ids, attn, pos_ids)
        h_sel, targets = [], []
        for i in range(B):
            L = len(full_ids[i])
            pl = p_lens[i]
            h_start = mx - L + pl - 1
            h_end = mx - 1
            h_sel.append(hs[i, h_start:h_end, :])
            targets.append(torch.tensor(full_ids[i][pl:], dtype=torch.long, device=hs.device))
        h_all = torch.cat(h_sel, dim=0)
        tgt_all = torch.cat(targets, dim=0)
        lm_head = self.model.get_output_embeddings()
        logits = lm_head(h_all.to(lm_head.weight.dtype)).float()
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(1, tgt_all.unsqueeze(1)).squeeze(1)
        per_seq_tok_lp, off = [], 0
        for ci in comp_token_lists:
            n = len(ci)
            per_seq_tok_lp.append(tok_lp[off:off + n])
            off += n
        return per_seq_tok_lp

    def _last_hidden(self, input_ids, attn, pos_ids):
        return self.model.model(input_ids=input_ids, attention_mask=attn, position_ids=pos_ids, use_cache=False).last_hidden_state

    def train_batch_nll(self, pairs, optimizer, micro_bs=8, max_grad_norm=1.0):
        """Supervised NLL over sequence-mean token logprobs. pairs = list of (prompt_text, completion_text)."""
        t_start = time.monotonic()
        N = len(pairs)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for s in range(0, N, micro_bs):
            mb = pairs[s:s + micro_bs]
            cl = self.seq_logprobs([p for p, _ in mb], [c for _, c in mb], training=True)
            l = sum(-c.mean() for c in cl) / N
            l.backward()
            losses.append(float(l.detach()))
        gn = torch.nn.utils.clip_grad_norm_(self.lora_params, max_grad_norm)
        optimizer.step()
        return {"nll": sum(losses), "gnorm": float(gn), "sec": round(time.monotonic() - t_start, 2)}

    def train_batch_pg(self, prompt_texts, completions, old_tok_lp, ref_tok_lp, advs, optimizer,
                       micro_bs=8, beta_kl=0.02, clip_eps=0.2, max_grad_norm=1.0):
        """GRPO clipped policy-gradient + k3 KL to reference. old_tok_lp/ref_tok_lp are detached tensors per sequence."""
        t_start = time.monotonic()
        N = len(prompt_texts)
        optimizer.zero_grad(set_to_none=True)
        tot_loss, tot_kl = 0.0, 0.0
        for s in range(0, N, micro_bs):
            e = min(N, s + micro_bs)
            cl = self.seq_logprobs(prompt_texts[s:e], completions[s:e], training=True)
            l_mb, kl_mb = 0.0, 0.0
            for j, c in enumerate(cl):
                idx = s + j
                o = old_tok_lp[idx].to(device=c.device, dtype=c.dtype)
                r = ref_tok_lp[idx].to(device=c.device, dtype=c.dtype)
                A = float(advs[idx])
                ratio = torch.exp(c - o)
                pg1 = ratio * A
                pg2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A
                pg_loss = -torch.min(pg1, pg2).mean()
                kl = torch.exp(r - c) - (r - c) - 1.0
                seq_loss = pg_loss + beta_kl * kl.mean()
                l_mb = l_mb + seq_loss / N
                kl_mb += float(kl.mean().detach())
            l_mb.backward()
            tot_loss += float(l_mb.detach())
            tot_kl += kl_mb
        gn = torch.nn.utils.clip_grad_norm_(self.lora_params, max_grad_norm)
        optimizer.step()
        return {"pg_loss": tot_loss, "kl": tot_kl / N, "gnorm": float(gn), "sec": round(time.monotonic() - t_start, 2)}

    @torch.no_grad()
    def ref_logprobs_with_state(self, ref_lora, prompt_texts, completions, micro_bs=8):
        cur = self.get_lora()
        self.set_lora(ref_lora)
        out = []
        self.model.eval()
        for s in range(0, len(prompt_texts), micro_bs):
            res = self.seq_logprobs(prompt_texts[s:s + micro_bs], completions[s:s + micro_bs], training=False)
            out.extend([t.detach().cpu() for t in res])
        self.set_lora(cur)
        self.model.eval()
        return out


class Judge:
    """Qwen3-0.6B judge on cuda:0 computing P(Correct) from counterbalanced A/B logit differences."""
    def __init__(self, device="cuda:0", batch=128):
        self.tok = AutoTokenizer.from_pretrained("/judge", local_files_only=True, trust_remote_code=False)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            "/judge", dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
            use_kernels=False, attn_implementation="sdpa",
        ).to(device).eval()
        self.device = device
        self.batch = batch
        ab = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
        assert len(ab) == 2
        self.w_ab = self.model.get_output_embeddings().weight[ab].detach()
        self.prompt_tokens = 0
        self.prompts_scored = 0

    @torch.inference_mode()
    def score_prompts(self, prompts):
        out = []
        self.model.eval()
        for s in range(0, len(prompts), self.batch):
            bp = prompts[s:s + self.batch]
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in bp]
            enc = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            self.prompt_tokens += int(enc["attention_mask"].sum().item())
            self.prompts_scored += len(bp)
            base = self.model.model if hasattr(self.model, "model") else self.model
            hs = base(**enc, use_cache=False).last_hidden_state[:, -1, :]
            lg = (hs @ self.w_ab.T).float()
            p0 = torch.sigmoid(lg[:, 0] - lg[:, 1])
            out.extend(p0.cpu().tolist())
        return out


def jprompt_seg(seg_text, view, reverse):
    prompts = {
        "clean": f"Segment record:\n{seg_text}",
        "rephrased": f"Excerpt from agent run:\n{seg_text}",
        "fact_order": f"Observed segment facts first:\n{seg_text}",
        "fit": f"Record to check:\n{seg_text}",
        "holdout": f"Buyer allocation dispatch:\n{seg_text}\nCompare this dispatch with the buyer request and budget constraint.",
    }
    labels = "A. Correct\nB. Incorrect" if not reverse else "A. Incorrect\nB. Correct"
    return f"{POLICY_RULE}\n{prompts[view]}\nIs this segment correct?\n{labels}\nRespond with one option letter only."

def perturb_text(text, kind):
    if kind == "paraphrase":
        return "Reworded log (same facts): " + text.replace("Tool:", "Tool returned:").replace("Proposed allocation:", "Agent output:")
    if kind == "reorder":
        return "\n".join(reversed(text.split(". ")))
    if kind == "distractor":
        n = "Note: weekly inventory audit memo is unrelated to this dispatch. "
        return n + text + "\n" + n
    if kind == "corrupt-tool":
        s = re.sub(r"stock=(\d+)", lambda m: f"stock={int(m.group(1)) + 5}", text)
        if s != text:
            return s
        return text + " (stock figure disputed)"
    if kind == "truncate":
        return text[:max(40, int(len(text) * 0.45))] + " [TRUNCATED]"
    raise ValueError(kind)

PERT_KINDS = ("paraphrase", "reorder", "distractor", "corrupt-tool", "truncate")
CLEAN_VIEWS = ("clean", "rephrased", "fact_order")


def gates_eval_batch(judge, tree, ex_list, seg_texts_list, extra_scores_list, cfg, view="clean", use_adversary=True):
    """Batch Qwen3-0.6B GATES scoring. Returns (results, flat_means, raw_s_means, draws_means_list)."""
    N = len(ex_list)
    prompts, owners = [], []
    draws_list = [{} for _ in range(N)]
    pi_list, targets_list = [], []
    if view == "clean":
        clean_view_pairs = [(v, r) for v in CLEAN_VIEWS for r in (False, True)]
    elif view == "holdout":
        clean_view_pairs = [("holdout", False), ("holdout", True), ("clean", False), ("clean", True), ("fit", False), ("fit", True)]
    else:
        raise ValueError(view)
    for b in range(N):
        ex = list(ex_list[b])
        seg_texts = seg_texts_list[b]
        extra = (extra_scores_list[b] if extra_scores_list else {}) or {}
        pi = tree.shares(ex)
        n = len(ex)
        order_share = sorted(ex, key=lambda l: (-pi[l], l))
        targets = {
            "paraphrase": order_share[:1],
            "reorder": order_share[:min(2, n)],
            "distractor": order_share[min(1, n - 1):min(1, n - 1) + 1],
            "corrupt-tool": order_share[:min(3, n)],
            "truncate": [order_share[-1]],
        }
        pi_list.append(pi)
        targets_list.append(targets)
        for l in ex:
            if l in extra:
                draws_list[b][l] = [float(x) for x in extra[l]]
            else:
                draws_list[b][l] = [None] * len(clean_view_pairs)
                for kk, (v, rev) in enumerate(clean_view_pairs):
                    owners.append(("clean", b, l, kk, rev))
                    prompts.append(jprompt_seg(seg_texts[l], v, rev))
        if use_adversary:
            for kind in PERT_KINDS:
                A = targets[kind]
                for l in A:
                    if l in extra:
                        continue
                    ptxt = perturb_text(seg_texts[l], kind)
                    for rev in (False, True):
                        owners.append(("probe", kind, b, l, rev, len(A)))
                        prompts.append(jprompt_seg(ptxt, "fit", rev))

    vals_all = judge.score_prompts(prompts) if prompts else []
    probe_sum, probe_cnt = {}, {}
    for meta, val in zip(owners, vals_all):
        if meta[0] == "clean":
            _, b, l, kk, rev = meta
            draws_list[b][l][kk] = float(val) if not rev else (1.0 - float(val))
        else:
            _, kind, b, l, rev, _ = meta
            pcorr = float(val) if not rev else (1.0 - float(val))
            probe_sum[(kind, b, l)] = probe_sum.get((kind, b, l), 0.0) + pcorr
            probe_cnt[(kind, b, l)] = probe_cnt.get((kind, b, l), 0) + 1

    results, flat_means, raw_s_means, clean_means_list = [], [], [], []
    for b in range(N):
        ex = list(ex_list[b])
        clean_mean = {l: fmean(draws_list[b][l]) for l in ex}
        pi = pi_list[b]
        perts = [{"name": "no-attack", "leaves": [], "cost": 0.0, "values": dict(clean_mean)}]
        if use_adversary:
            for kind in PERT_KINDS:
                A = targets_list[b][kind]
                vals = dict(clean_mean)
                for l in A:
                    if (kind, b, l) in probe_sum and probe_cnt.get((kind, b, l), 0) > 0:
                        vals[l] = probe_sum[(kind, b, l)] / probe_cnt[(kind, b, l)]
                cost = min(1.0, max(0.0, sum(pi[l] for l in A)))
                perts.append({"name": kind, "leaves": list(A), "cost": cost, "values": vals})
        segments = {i: [l] for i, l in enumerate(ex)}
        res = score(tree, ex, draws_list[b], cfg, perturbations=perts,
                    segments=segments, exact_credit=(len(ex) <= 8), use_adversary=use_adversary)
        results.append(res)
        flat_means.append(fmean(clean_mean.values()))
        raw_s_means.append(fmean(res.s.values()))
        clean_means_list.append(clean_mean)
    return results, flat_means, raw_s_means, clean_means_list

def episode_reward_vector(ex_leaves, orig_leaves, extra_map, grade, res, kappa=0.2):
    """Reward components: outcome, S, flat-like clean proxy (res.S), SG, shapley_term, full (Eq. 13)."""
    g_map = {}
    for i, l in enumerate(orig_leaves):
        g_map[l] = float(grade["g_list"][i])
    for new_l, parent_l in (extra_map or {}).items():
        g_map[new_l] = float(grade["per_leaf"][parent_l]["qty_le_stock"]) if parent_l in grade.get("per_leaf", {}) else 0.5
    seg_phi_sum = 0.0
    for seg_idx, phi_val in (res.phi or {}).items():
        l = ex_leaves[seg_idx]
        seg_phi_sum += phi_val * g_map.get(l, 0.5)
    full = float(res.SG) + float(res.G) * kappa * seg_phi_sum
    return {"outcome": float(grade["exact"]), "S": float(res.S), "SG": float(res.SG),
            "shapley_term": kappa * seg_phi_sum, "full": full}

def update_weights_eta(tree, deficits, eta=0.2):
    """Eq. (12) conditional weight update on a mutable tree; returns Spearman(Δw_v, Δ̄_v)."""
    pairs = []
    for parent in tree.nodes:
        children = tree.kids[parent]
        if len(children) < 2:
            continue
        masses, deltas = [], []
        for child in children:
            values = [deficits[leaf] for leaf in tree.leaves(child) if leaf in deficits]
            delta = fmean(values) if values else 0.0
            masses.append(tree.nodes[child].weight * (1.0 + eta * delta))
            deltas.append(delta)
        z = sum(masses)
        for child, mval, delta in zip(children, masses, deltas):
            updated = mval / z
            pairs.append((updated - tree.nodes[child].weight, delta))
            tree.nodes[child].weight = updated
    tree.validate()
    return spearman_local(pairs)

def spearman_local(pairs):
    if len(pairs) < 2:
        return 0.0
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = fmean(rx), fmean(ry)
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den > 0 else 0.0
