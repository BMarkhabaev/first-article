"""Паттерны QK голов только слоя 0.

Метки отчёта (предыдущий токен, сам токен, окно, дальний контекст) — по расстоянию.
Логит слоя 0 уже разложен в head_mechanisms.py на позиционное ядро и заметность ключа.
Здесь для каждой головы это ядро P(Δ) и заметность β(токен) считаются по тем же логитам,
и β проверяется на две формы:

  токены   — короткий список отдельных токенов;
  n-грамма — одна и та же добавка у токенов, которые делят кусок из 3 букв
             (poet / poems / poetic).

Заменяется только смешение слоя 0: s = P(Δ) + β(ключ) [+ γ, если ключ — тот же токен].
v и выходная проекция остаются исходными. Тест — WikiText-2 и Github, compare_lm.

  python layer0_patterns.py --model 0.6b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from detlayers.common import calibration_windows, load_model, pick_device, wikitext_windows  # noqa: E402
from detlayers.methods import Replacement  # noqa: E402
from detlayers.metrics import compare_lm  # noqa: E402
from table_attention import attach_tap, project  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

# метки слоя 0 из brief/heads_*_layers.tex
COARSE = {
    "0.6b": {
        0: "дальний контекст", 1: "сам токен", 2: "предыдущий токен", 3: "сам токен",
        4: "окно ≤ 64", 5: "сам токен", 6: "дальний контекст (равномерно)", 7: "сам токен",
        8: "дальний контекст", 9: "сам токен", 10: "локальное окно ≤ 8", 11: "дальний контекст",
        12: "сам токен", 13: "окно ≤ 64", 14: "сам токен", 15: "сам токен",
    },
    "pocket0.3b": {
        0: "дальний контекст (равномерно)", 1: "дальний контекст", 2: "предыдущий токен",
        3: "дальний контекст (равномерно)", 4: "окно ≤ 64", 5: "окно ≤ 64",
        6: "дальний контекст (равномерно)", 7: "дальний контекст (равномерно)",
        8: "дальний контекст (равномерно)", 9: "дальний контекст (равномерно)",
        10: "дальний контекст (равномерно)", 11: "окно ≤ 64",
        12: "дальний контекст (равномерно)", 13: "дальний контекст (равномерно)",
    },
}
SHRINK = 16
MIN_COUNT = 8
LIST_N = 20
LIST_MIN = 0.6
NGRAM_N = 3
NGRAM_DF = 4
NGRAM_R2 = 0.4


def show(tok, i: int) -> str:
    return repr(tok.decode([int(i)]))[1:-1]


def letters(raw: str) -> str:
    s = raw.replace("Ġ", " ").replace("Ċ", "\n")
    if s.startswith(" "):
        s = s[1:]
    return "".join(c.lower() for c in s if c.isalpha())


def char_ngrams(raw: str) -> list[str]:
    t = letters(raw)
    if len(t) < NGRAM_N:
        return []
    return [t[i:i + NGRAM_N] for i in range(len(t) - NGRAM_N + 1)]


@torch.no_grad()
def true_scores(model, ids_cpu: torch.Tensor) -> torch.Tensor:
    """Логиты слоя 0, (H, T, T), CPU. Та же проекция, что в table_attention.project, плюс RoPE."""
    device = next(model.parameters()).device
    layer = model.model.layers[0]
    att = layer.self_attn
    ids = ids_cpu.to(device)
    h = layer.input_layernorm(model.model.embed_tokens(ids[None]))
    shape = (*h.shape[:-1], -1, att.head_dim)
    q = att.q_norm(att.q_proj(h).view(shape)).transpose(1, 2)
    k = att.k_norm(att.k_proj(h).view(shape)).transpose(1, 2)
    pos = torch.arange(ids.shape[0], device=device)[None]
    cos, sin = model.model.rotary_emb(h, pos)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, att.num_key_value_groups)
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * att.scaling
    return s[0].cpu()


@torch.no_grad()
def true_v(model, ids_cpu: torch.Tensor) -> torch.Tensor:
    device = next(model.parameters()).device
    layer = model.model.layers[0]
    att = layer.self_attn
    ids = ids_cpu.to(device)
    h = layer.input_layernorm(model.model.embed_tokens(ids[None]))
    shape = (*h.shape[:-1], -1, att.head_dim)
    v = att.v_proj(h).view(shape).transpose(1, 2)
    v = repeat_kv(v, att.num_key_value_groups)
    return v[0].float().cpu()


def accumulate_P(p_sum, p_cnt, scores):
    T = scores.shape[-1]
    for d in range(T):
        diag = torch.diagonal(scores, offset=-d, dim1=-2, dim2=-1)
        p_sum[:, d] += diag.sum(-1)
        p_cnt[d] += diag.shape[-1]


@torch.no_grad()
def beta_from_weights(model, windows, p_cnt, occ):
    """Заметность ключа из весов: средний запрос против k(токена), усреднённая по Δ
    с теми же весами, что и ядро P. То же слагаемое, что заметность ключа в head_mechanisms.py.
    Возвращает β (H, V), уже с нулевым средним по встреченным токенам."""
    device = next(model.parameters()).device
    layer = model.model.layers[0]
    att = layer.self_attn
    H = att.config.num_attention_heads
    G = att.config.num_key_value_heads
    D = att.head_dim
    M, rep = D // 2, H // G
    theta = model.model.rotary_emb.inv_freq.detach().float().cpu().double()
    scale = float(att.scaling)
    q_sum = torch.zeros(H, D, dtype=torch.float64)
    n = 0
    for w in windows:
        h = layer.input_layernorm(model.model.embed_tokens(w.to(device)[None]))
        q, _, _ = project(att, h)
        q_sum += q[0].float().cpu().double().sum(0)
        n += w.shape[0]
    zq = torch.complex(q_sum[:, :M] / n, q_sum[:, M:] / n)
    weight = p_cnt.double()
    weight = weight / weight.sum()
    rot = (weight[:, None] * torch.exp(1j * torch.arange(weight.shape[0], dtype=torch.float64)[:, None] * theta[None, :])).sum(0)
    zqr = zq * rot
    E = model.model.embed_tokens.weight
    beta = torch.empty(H, E.shape[0])
    for s0 in range(0, E.shape[0], 8192):
        h = layer.input_layernorm(E[s0:s0 + 8192])
        _, k, _ = project(att, h)
        kd = k.float().cpu().double()
        zk = torch.complex(kd[..., :M], kd[..., M:])
        for g in range(G):
            hs = slice(g * rep, (g + 1) * rep)
            sc = scale * torch.einsum("hm,nm->hn", zqr[hs], zk[:, g].conj()).real
            beta[hs, s0:s0 + sc.shape[1]] = sc.float()
    seen = occ > 0
    for h in range(H):
        m = (beta[h, seen].double() * occ[seen]).sum() / occ[seen].sum()
        beta[h] -= float(m)
    return beta


def fit_ngram(beta_h, count, gram_ids, df_ids, n_grams):
    """β(токен) ≈ сумма весов его буквенных n-грамм. Как backfitting в build_ngram."""
    g = torch.zeros(n_grams, dtype=torch.float64)
    pred = torch.zeros(beta_h.shape[0], dtype=torch.float64)
    use = (count >= 2).nonzero().flatten().tolist()
    owners = [[] for _ in range(n_grams)]
    for tid in use:
        for gid in gram_ids[tid]:
            owners[gid].append(tid)
    for _ in range(3):
        for gid, tids in enumerate(owners):
            if len(tids) < NGRAM_DF:
                continue
            num = 0.0
            den = 0.0
            for tid in tids:
                num += float(count[tid]) * (float(beta_h[tid]) - float(pred[tid]) + float(g[gid]))
                den += float(count[tid])
            new = num / (den + SHRINK)
            shift = new - float(g[gid])
            g[gid] = new
            for tid in tids:
                pred[tid] += shift
    ss_res = ss_tot = 0.0
    for tid in use:
        w = float(count[tid])
        err = float(beta_h[tid]) - float(pred[tid])
        ss_res += w * err * err
        ss_tot += w * float(beta_h[tid]) ** 2
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0
    return g, r2


def pattern_logits(ids, P, beta, gamma) -> torch.Tensor:
    T = ids.shape[0]
    pos = torch.arange(T, device=ids.device)
    delta = (pos[:, None] - pos[None, :]).clamp(0, P.shape[1] - 1)
    s = P[:, delta].float() + beta[:, ids].float().unsqueeze(1)
    same = (ids[:, None] == ids[None, :]) & (pos[:, None] > pos[None, :])
    s = s + gamma.float()[:, None, None] * same.float()
    return s.masked_fill(pos[None, :] > pos[:, None], float("-inf"))


def attend(logits):
    return torch.softmax(logits, -1)


def cosine_kl(s_true, logits, v):
    causal = torch.triu(torch.ones(s_true.shape[-1], s_true.shape[-1], dtype=torch.bool), 1)
    at = attend(s_true.masked_fill(causal, float("-inf")))
    ah = attend(logits)
    start = 8
    ot, oh = at[:, start:] @ v, ah[:, start:] @ v
    cos = ((ot * oh).sum(-1) / (ot.norm(dim=-1).clamp_min(1e-6) * oh.norm(dim=-1).clamp_min(1e-6))).mean(-1)
    p, q = at[:, start:].clamp_min(1e-9), ah[:, start:].clamp_min(1e-9)
    kl = (p * (p.log() - q.log())).sum(-1).mean(-1)
    return cos, kl


def fit_gamma(model, windows, P, beta):
    """γ — добавка, когда ключ тот же токен и Δ > 0. Одна константа на голову."""
    H = P.shape[0]
    num, den = torch.zeros(H), torch.zeros(H)
    for w in windows:
        s = true_scores(model, w)
        T = w.shape[0]
        pos = torch.arange(T)
        delta = (pos[:, None] - pos[None, :]).clamp(min=0)
        resid = s - P[:, delta] - beta[:, w].unsqueeze(1)
        same = (w[:, None] == w[None, :]) & (pos[:, None] > pos[None, :])
        num += (resid * same).sum((-1, -2))
        den += same.sum()
    return num / den.clamp_min(1)


def eval_heads(model, windows, P, beta, gamma):
    cos, kl = [], []
    for w in windows:
        s, v = true_scores(model, w), true_v(model, w)
        logits = pattern_logits(w, P, beta, gamma)
        c, k = cosine_kl(s, logits, v)
        cos.append(c)
        kl.append(k)
    return torch.stack(cos).mean(0), torch.stack(kl).mean(0)


def collect_code(tok, seq, n_need, per_doc=2):
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    wins, docs = [], 0
    for row in ds:
        if row["meta"]["pile_set_name"] != "Github":
            continue
        docs += 1
        ids = tok(row["text"], add_special_tokens=False, return_tensors="pt").input_ids[0]
        take = 0
        for s in range(0, ids.numel() - seq + 1, seq):
            wins.append(ids[s:s + seq].clone())
            take += 1
            if take >= per_doc:
                break
        if len(wins) >= n_need:
            break
    print(f"код: {len(wins)} окон из {docs} файлов Github", flush=True)
    return wins


def take(wins, a, b):
    if len(wins) < b:
        raise SystemExit(f"окон {len(wins)}, нужно {b}")
    return wins[a:b]


class PatternAttn(torch.nn.Module):
    def __init__(self, orig, tap, P, beta, gamma):
        super().__init__()
        self.orig, self.tap = orig, tap
        self.head_dim = orig.head_dim
        self.groups = orig.num_key_value_groups
        self.register_buffer("P", P.float())
        self.register_buffer("beta", beta.float())
        self.register_buffer("gamma", gamma.float())

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        o = self.orig
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        v = repeat_kv(o.v_proj(hidden_states).view(shape).transpose(1, 2), self.groups)
        ids = self.tap.ids
        outs = []
        for b in range(hidden_states.shape[0]):
            a = attend(pattern_logits(ids[b].long(), self.P, self.beta, self.gamma))
            outs.append(a @ v[b].float())
        out = torch.stack(outs).to(hidden_states.dtype).transpose(1, 2).reshape(*hidden_states.shape[:-1], -1)
        return o.o_proj(out), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pocket0.3b")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--fit", type=int, default=6)
    ap.add_argument("--dev", type=int, default=2)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    device = pick_device(args.device)
    print(f"модель {args.model}, устройство {device}", flush=True)
    model, tok = load_model(args.model, device, "fp32")
    H = model.config.num_attention_heads
    V = model.model.embed_tokens.num_embeddings
    seq = args.seq

    raws = [""] * V
    ntok = min(V, len(tok))
    for s in range(0, ntok, 20000):
        chunk = tok.convert_ids_to_tokens(list(range(s, min(ntok, s + 20000))))
        for i, raw in enumerate(chunk):
            raws[s + i] = raw if isinstance(raw, str) else ""

    en = list(calibration_windows(tok, (args.fit + args.dev) * seq, seq))
    en_fit, en_dev = take(en, 0, args.fit), take(en, args.fit, args.fit + args.dev)
    en_test = list(wikitext_windows(tok, "wikitext-2-raw-v1", "test", seq, max_windows=args.test))
    code = collect_code(tok, seq, args.fit + args.dev + args.test)
    code_fit = take(code, 0, args.fit)
    code_dev = take(code, args.fit, args.fit + args.dev)
    code_test = take(code, args.fit + args.dev, args.fit + args.dev + args.test)
    fit_w = en_fit + code_fit
    dev_w = en_dev + code_dev
    print(f"окна: обучение {len(fit_w)}, выбор {len(dev_w)}, тест англ {len(en_test)} / код {len(code_test)}", flush=True)

    p_sum = torch.zeros(H, seq, dtype=torch.float64)
    p_cnt = torch.zeros(seq, dtype=torch.float64)
    occ = torch.zeros(V, dtype=torch.float64)
    for w in fit_w:
        s = true_scores(model, w)
        accumulate_P(p_sum, p_cnt, s)
        occ += torch.bincount(w, minlength=V).double()
    P = (p_sum / p_cnt.clamp_min(1)).float()
    print("заметность ключа из весов", flush=True)
    beta_raw = beta_from_weights(model, fit_w, p_cnt, occ)
    shrink = occ / (occ + SHRINK)
    beta_full = (beta_raw * shrink).float()  # невстреченный токен → 0
    b_cnt = occ
    ok = occ >= MIN_COUNT

    # n-граммы букв, которые встречаются хотя бы у NGRAM_DF разных частых токенов
    gram_index = {}
    gram_ids = [[] for _ in range(V)]
    pool = (occ >= 2).nonzero().flatten().tolist()
    for tid in pool:
        for g in set(char_ngrams(raws[tid])):
            gid = gram_index.setdefault(g, len(gram_index))
            gram_ids[tid].append(gid)
    df = torch.zeros(len(gram_index))
    for tid in pool:
        for gid in set(gram_ids[tid]):
            df[gid] += 1
    keep = {gid for gid, name in ((i, n) for n, i in gram_index.items()) if float(df[gid]) >= NGRAM_DF}
    print(f"частых токенов {int(ok.sum())}, разных n-грамм {len(gram_index)}", flush=True)
    # перенумерация оставленных
    new_id, names = {}, []
    for name, gid in gram_index.items():
        if gid in keep:
            new_id[gid] = len(names)
            names.append(name)
    gram_ids = [[new_id[g] for g in ids if g in new_id] for ids in gram_ids]
    print(f"n-грамм с частотой ≥ {NGRAM_DF}: {len(names)}", flush=True)

    ngram_w = torch.zeros(H, max(len(names), 1), dtype=torch.float64)
    ngram_r2 = torch.zeros(H)
    beta_ng = torch.zeros(H, V)
    name_of = {n: i for i, n in enumerate(names)}
    tok_grams = [[] for _ in range(V)]
    for tid, raw in enumerate(raws):
        if raw:
            tok_grams[tid] = [name_of[g] for g in set(char_ngrams(raw)) if g in name_of]
    for h in range(H):
        g, r2 = fit_ngram(beta_raw[h].double(), b_cnt, gram_ids, None, len(names))
        if len(names):
            ngram_w[h, :len(names)] = g
        ngram_r2[h] = r2
        acc = [0.0] * V
        for tid, ids in enumerate(tok_grams):
            if ids:
                acc[tid] = float(sum(g[i] for i in ids))
        beta_ng[h] = torch.tensor(acc)
    beta_ng = beta_ng.float()

    beta_list = torch.zeros(H, V)
    lists = []
    for h in range(H):
        m = beta_raw[h].clone()
        m[~ok] = 0
        order = torch.argsort(m.abs(), descending=True)
        chosen = []
        for tid in order.tolist():
            val = float(m[tid])
            if abs(val) < LIST_MIN or not bool(ok[tid]):
                break
            chosen.append((tid, val))
            if len(chosen) >= LIST_N:
                break
        lists.append(chosen)
        for tid, val in chosen:
            beta_list[h, tid] = val

    zeros = torch.zeros(H, V)
    gamma0 = torch.zeros(H)
    cands = {
        "pos": (zeros, gamma0),
        "token": (beta_list, fit_gamma(model, fit_w, P, beta_list)),
        "ngram": (beta_ng, fit_gamma(model, fit_w, P, beta_ng)),
        "full": (beta_full, fit_gamma(model, fit_w, P, beta_full)),
    }
    # γ только там, где он не нулевой по смыслу: сравнение с γ=0 на выборе
    print("выбор на отложенных окнах", flush=True)
    dev_cos, dev_kl, pure_pos = {}, {}, None
    for name, (b, g) in list(cands.items()):
        # вариант без γ
        c0, k0 = eval_heads(model, dev_w, P, b, gamma0)
        if name == "pos":
            pure_pos = c0
        c1, k1 = eval_heads(model, dev_w, P, b, g)
        # по головам оставить γ, если он поднимает косинус
        use = c1 > c0 + 0.005
        g = torch.where(use, g, gamma0)
        cands[name] = (b, g)
        dev_cos[name] = torch.where(use, c1, c0)
        dev_kl[name] = torch.where(use, k1, k0)
        print(f"  {name:6} косинус {dev_cos[name].mean():.3f}  KL {dev_kl[name].mean():.3f}", flush=True)

    modes, beta_sel, gamma_sel = [], torch.zeros(H, V), torch.zeros(H)
    for h in range(H):
        # n-грамма, если она держит β и не хуже списка токенов на выходе головы
        base = float(pure_pos[h])
        if float(ngram_r2[h]) >= NGRAM_R2 and float(dev_cos["ngram"][h]) >= float(dev_cos["token"][h]) - 0.01 \
                and float(dev_cos["ngram"][h]) >= base + 0.015:
            mode = "ngram"
        elif float(dev_cos["token"][h]) >= base + 0.015:
            mode = "token"
        else:
            mode = "pos"
        modes.append(mode)
        beta_sel[h] = cands[mode][0][h]
        gamma_sel[h] = cands[mode][1][h]

    tap = attach_tap(model)
    module = PatternAttn(model.model.layers[0].self_attn, tap, P, beta_sel, gamma_sel).to(device)
    rep = Replacement(model)
    rep.add(0, "self_attn", module)

    def run_lm(domain, wins, beta, gamma, title):
        module.beta.copy_(beta.to(module.beta.device))
        module.gamma.copy_(gamma.to(module.gamma.device))
        print(f"модель: {title}, {domain}, {len(wins)} окон", flush=True)
        res = compare_lm(model, rep, torch.stack(wins), device, bs=1)
        keep = {k: res[k] for k in ("ppl_teacher", "ppl", "kl", "top1_agree", "rel_err_final", "tokens")}
        print(f"  PPL {keep['ppl_teacher']:.2f} → {keep['ppl']:.2f}  KL {keep['kl']:.4f}  top1 {keep['top1_agree']:.3f}", flush=True)
        return keep

    lm = {}
    packs = {
        "pos": (zeros, gamma0),
        "pattern": (beta_sel, gamma_sel),
        "full": cands["full"],
    }
    for key, (b, g) in packs.items():
        lm[key] = {
            "en": run_lm("английский", en_test, b, g, key),
            "code": run_lm("код", code_test, b, g, key),
        }

    heads = []
    gram_names = names
    for h in range(H):
        top_g = []
        if len(gram_names):
            order = torch.argsort(ngram_w[h].abs(), descending=True)[:8]
            for i in order.tolist():
                if abs(float(ngram_w[h, i])) < 0.25:
                    continue
                top_g.append({"ngram": gram_names[i], "logit": round(float(ngram_w[h, i]), 2)})
        heads.append({
            "head": h,
            "coarse": COARSE.get(args.model, {}).get(h, ""),
            "mode": modes[h],
            "beta_std": round(float((beta_raw[h].double().pow(2) * b_cnt).sum().sqrt() / b_cnt.sum().sqrt().clamp_min(1)), 2),
            "ngram_r2": round(float(ngram_r2[h]), 2),
            "dev_cosine": {k: round(float(dev_cos[k][h]), 3) for k in dev_cos} | {"pos_pure": round(float(pure_pos[h]), 3)},
            "tokens": [{"token": show(tok, tid), "beta": round(val, 2)} for tid, val in lists[h]],
            "ngrams": top_g[:6],
            "gamma": round(float(gamma_sel[h]), 2),
        })
    res = {
        "model": args.model, "seq": seq,
        "fit_windows": len(fit_w), "test_windows": {"en": len(en_test), "code": len(code_test)},
        "seconds": round(time.time() - t0, 1), "heads": heads, "lm": lm,
    }
    out = ROOT / "results" / args.model / "heads"
    out.mkdir(parents=True, exist_ok=True)
    (out / "layer0_patterns.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (out / "layer0_patterns.md").write_text(render(res))
    print(f"сохранено {out / 'layer0_patterns.md'} за {res['seconds']} с", flush=True)


def render(res) -> str:
    ru = {"pos": "только расстояние", "token": "список токенов", "ngram": "n-грамма кусков"}
    L = [
        f"# Паттерны QK, слой 0: {res['model']}",
        "",
        "Метки из отчёта по головам описывают только расстояние. Логит головы слоя 0 заменяется на ядро P(Δ) "
        "плюс заметность ключа β — либо короткий список токенов, либо общая n-грамма из трёх букв. "
        "Это два слагаемых разложения из разбора голов, без голов следующих слоёв.",
        "",
        f"Окна по {res['seq']} токенов, обучение на {res['fit_windows']} окнах WikiText-103 и Github. "
        f"Тест: WikiText-2, {res['test_windows']['en']} окон, и Github, {res['test_windows']['code']} окон.",
        "",
        "## Замена слоя 0",
        "",
        "| замена | англ. PPL | англ. KL | англ. top-1 | код PPL | код KL | код top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    e0, c0 = res["lm"]["pos"]["en"], res["lm"]["pos"]["code"]
    L.append(f"| исходная | {e0['ppl_teacher']:.2f} | 0 | 1 | {c0['ppl_teacher']:.2f} | 0 | 1 |")
    for key, title in (("pos", "только P(Δ), метки по расстоянию"),
                       ("pattern", "свой паттерн головы"),
                       ("full", "β каждого увиденного токена")):
        e, c = res["lm"][key]["en"], res["lm"][key]["code"]
        L.append(f"| {title} | {e['ppl']:.2f} | {e['kl']:.4f} | {e['top1_agree']:.3f} | {c['ppl']:.2f} | {c['kl']:.4f} | {c['top1_agree']:.3f} |")
    L += ["", "## Головы", "",
          "| h | метка по расстоянию | паттерн | R² n-граммы | косинус P | косинус паттерна | косинус полного β |",
          "|---:|---|---|---:|---:|---:|---:|"]
    for h in res["heads"]:
        cos = h["dev_cosine"]
        L.append(f"| {h['head']} | {h['coarse']} | {ru[h['mode']]} | {h['ngram_r2']:.2f} | {cos['pos_pure']:.3f} | {cos[h['mode']]:.3f} | {cos['full']:.3f} |")
    L.append("")
    for h in res["heads"]:
        L.append(f"### Голова {h['head']}: {ru[h['mode']]}")
        L.append("")
        L.append(f"Метка по расстоянию: {h['coarse']}. Разброс β = {h['beta_std']}. "
                 f"Тот же токен: {h['gamma']:+.2f} логита.")
        if h["tokens"]:
            L.append("Токены: " + ", ".join(f"{t['token']} ({t['beta']:+.1f})" for t in h["tokens"]) + ".")
        if h["ngrams"]:
            L.append("n-граммы: " + ", ".join(f"«{t['ngram']}» {t['logit']:+.2f}" for t in h["ngrams"]) + ".")
        L.append("")
    L.append("Косинус — сходство выхода головы с исходной на отложенных окнах. "
             "Полное β — заметность ключа из весов, приглушённая у редких токенов. "
             "Это потолок замены, в которой ключ выбирается только по своему токену, без пары запрос–ключ.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
