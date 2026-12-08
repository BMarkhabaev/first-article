"""Максимум логита пары слоя 0 только по токенам, которые встречаются в тексте,
и проверка, забирают ли ключи «电» и « Your» внимание.

Калибровка та же, что в head_mechanisms.py: 262 144 токена WikiText-103 train.
Пороги — число вхождений в этой калибровке: ≥1, ≥3 (как в разборе голов), ≥20.

Внимание считается по формуле из таблиц RoPE, без полного прохода модели.
Окна — WikiText-103 train, длина 16 384, чтобы после ключа умещался период m=17 (9676).
Две проверки:
  текст    — ключ уже стоит в тексте; берётся запрос в пределах одного периода,
             у которого косинус m=17 к этому ключу максимален;
  вставка  — в реальное окно на лучшее для данного запроса расстояние ставится
             «电» (головы 0–6) или « Your» (головы 7–13), логит этой позиции
             заменяется, остальная строка остаётся прежней.

  python mnn_layer0_pair_seen.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from detlayers.common import calibration_windows, pick_device, wikitext_windows  # noqa: E402
from mnn_layer0_pair_max import (  # noqa: E402
    MODEL_DIR,
    REP,
    angles,
    load_tables,
    search_head,
    show,
)

OUT = ROOT / "results" / "mnn_pocket" / "layer0_pair_seen.json"
CALIB_TOKENS = 262_144
THRESHOLDS = (1, 3, 20)
WIN_LEN = 16_384
N_WIN = 4
PERIOD_M = 9676  # период частоты m=17; окно длиннее, чтобы период помещался


def cart(amp, ang):
    return torch.cat([amp * torch.cos(ang), amp * torch.sin(ang)], -1)


def rope(x, pos, theta):
    a, b = x[..., :32], x[..., 32:]
    w = pos.to(torch.float32)[:, None] * theta[None, :]
    c, s = w.cos(), w.sin()
    return torch.cat([a * c - b * s, a * s + b * c], -1)


def head_logits(ids, h, g, aq, pq, ak, pk, theta, scale):
    pos = torch.arange(ids.numel())
    q = rope(cart(aq[ids, h], pq[ids, h]), pos, theta)
    k = rope(cart(ak[ids, g], pk[ids, g]), pos, theta)
    return (q @ k.T) * scale


def pair_over_delta(q_abs, q_arg, k_abs, k_arg, theta, scale, n_delta):
    """Логит для расстояний 1..n_delta. q_abs: (Q, 32), k_abs: (32,)."""
    R = q_abs * k_abs[None, :]
    phi = q_arg - k_arg[None, :]
    best = torch.full((q_abs.shape[0],), -1e30)
    arg = torch.zeros(q_abs.shape[0], dtype=torch.long)
    step = 1024
    for s in range(0, n_delta, step):
        d = torch.arange(s + 1, min(s + step, n_delta) + 1)
        ang = d[:, None].float() * theta[None, :]
        f = scale * (R[:, None, :] * torch.cos(ang[None, :, :] + phi[:, None, :])).sum(-1)
        v, ix = f.max(dim=1)
        take = v > best
        best = torch.where(take, v, best)
        arg = torch.where(take, ix + s + 1, arg)
    return best, arg


def one_ids(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def pack_max(rec):
    m = rec["max"]
    m17 = next(c["contrib"] for c in rec["freq_contrib_at_max"] if c["m"] == 17)
    return {
        "logit": m["logit"], "delta": m["delta"],
        "query_id": m["query_id"], "key_id": m["key_id"],
        "query": m["query"], "key": m["key"],
        "ceiling": m["ceiling"], "m17": m17,
        "at_0": rec["range"]["at_0"],
    }


def search_sets(aq, pq, ak, pk, theta, scale, tok, device, cnt):
    C, S = angles(theta)
    sets = {}
    for thr in THRESHOLDS:
        sel = (cnt >= thr).nonzero().flatten()
        mass = float(cnt[sel].sum() / cnt.sum()) if sel.numel() else 0.0
        print(f"порог ≥{thr}: токенов {sel.numel()}, масса {mass:.3f}", flush=True)
        heads = []
        for h in range(aq.shape[1]):
            g = h // REP
            rec = search_head(
                h, aq[sel, h], pq[sel, h], ak[sel, g], pk[sel, g],
                C, S, theta, scale, tok, device, vocab_ids=sel,
            )
            heads.append(pack_max(rec))
        sets[str(thr)] = {"n_tokens": int(sel.numel()), "mass": mass, "heads": heads}
    return sets


@torch.no_grad()
def refine_seen(sets, tok):
    """Победителей порога ≥3 пересчитать из весов в fp32."""
    from transformers import AutoModelForCausalLM

    heads = sets["3"]["heads"]
    ids = sorted({p["query_id"] for p in heads} | {p["key_id"] for p in heads})
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32, attn_implementation="eager").eval()
    layer = model.model.layers[0]
    att = layer.self_attn
    cfg = model.config
    H, G, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    x = layer.input_layernorm(model.model.embed_tokens.weight[ids].float())
    q = att.q_norm(att.q_proj(x).view(-1, H, D))
    k = att.k_norm(att.k_proj(x).view(-1, G, D))
    zq = torch.complex(q[..., : D // 2].detach(), q[..., D // 2 :].detach())
    zk = torch.complex(k[..., : D // 2].detach(), k[..., D // 2 :].detach())
    index = {t: i for i, t in enumerate(ids)}
    th = model.model.rotary_emb.inv_freq.detach().double()
    sc = float(att.scaling)
    dist = torch.arange(40960)
    for h, p in enumerate(heads):
        g = h // REP
        iq, ik = index[p["query_id"]], index[p["key_id"]]
        R = (zq.abs()[iq, h] * zk.abs()[ik, g]).double()
        phi = (zq.angle()[iq, h] - zk.angle()[ik, g]).double()
        f = sc * (R[None, :] * torch.cos(th[None, :] * dist[:, None] + phi[None, :])).sum(-1)
        v, ix = f.max(dim=0)
        p["logit_fp32"] = float(v)
        p["delta_fp32"] = int(ix)
        p["m17_fp32"] = float(sc * R[17])
        p["query_piece"] = tok.convert_ids_to_tokens(p["query_id"])
        p["key_piece"] = tok.convert_ids_to_tokens(p["key_id"])
        print(
            f"fp32 ≥3 голова {h:2d}: {p['logit_fp32']:.2f} Δ={p['delta_fp32']} "
            f"{p['query_piece']} → {p['key_piece']}",
            flush=True,
        )


def natural_long(aq, pq, ak, pk, theta, scale, ids, key_g0, key_g1, win_len=WIN_LEN):
    """Вхождения ключа в длинном тексте: запрос, где косинус m=17 равен 1, внутри окна win_len."""
    period = int(torch.ceil(2 * torch.pi / theta[17]).item())
    groups = {0: key_g0, 1: key_g1}
    heads = []
    for h in range(14):
        g = h // REP
        hits = []
        for kid in groups[g]:
            js = (ids == kid).nonzero().flatten().tolist()
            for j in js:
                lo = max(0, j - 2048)
                if lo + win_len > ids.numel():
                    lo = ids.numel() - win_len
                if lo < 0 or not (lo <= j < lo + win_len and j + period < lo + win_len):
                    hits.append({"key_id": int(kid), "pos": int(j), "fits": False})
                    continue
                chunk = ids[lo : lo + win_len]
                jj = j - lo
                logits = head_logits(chunk, h, g, aq, pq, ak, pk, theta, scale)
                causal = torch.arange(win_len)[None, :] <= torch.arange(win_len)[:, None]
                prob = torch.softmax(logits.masked_fill(~causal, float("-inf")), dim=-1)
                t = torch.arange(jj + 1, jj + 1 + period)
                delta = (t - jj).float()
                cos = torch.cos(theta[17] * delta + pq[chunk[t], h, 17] - pk[kid, g, 17])
                k = int(cos.argmax())
                ts = int(t[k])
                hits.append({
                    "key_id": int(kid), "pos": int(j), "fits": True,
                    "cos": float(cos[k]), "delta": int(delta[k]),
                    "p": float(prob[ts, jj]), "logit": float(logits[ts, jj]),
                    "argmax": bool(int(prob[ts].argmax()) == jj),
                    "row_max": float(logits[ts, : ts + 1].max()),
                })
                del logits, prob
        heads.append({"head": h, "n": len(hits), "hits": hits})
    return heads


def attention(aq, pq, ak, pk, theta, scale, tok, wins, key_g0, key_g1):
    """Вхождения в тексте и вставка ключа на расстояние, где логит пары максимален."""
    T = wins.shape[1]
    period = int(torch.ceil(2 * torch.pi / theta[17]).item())
    if T <= period:
        raise SystemExit(f"окно {T} короче периода m=17 ({period})")
    targets = {0: key_g0, 1: key_g1}
    nat = [{"n_occ_room": 0, "cos": 0.0, "p": 0.0, "logit": 0.0, "argmax": 0} for _ in range(14)]
    spl = [{"n": 0, "p": 0.0, "logit": 0.0, "argmax": 0, "row_max": 0.0, "delta": 0.0} for _ in range(14)]
    # сколько раз ключи вообще встретились, без требования места под период
    present = {int(t): int((wins == t).sum()) for t in set(key_g0 + key_g1)}
    for w_i, ids in enumerate(wins):
        print(f"окно {w_i + 1}/{wins.shape[0]}", flush=True)
        for h in range(14):
            g = h // REP
            keys = targets[g]
            logits = head_logits(ids, h, g, aq, pq, ak, pk, theta, scale)
            causal = torch.arange(T)[None, :] <= torch.arange(T)[:, None]
            prob = torch.softmax(logits.masked_fill(~causal, float("-inf")), dim=-1)
            # --- ключ уже в тексте, после него есть целый период
            for kid in keys:
                js = (ids == kid).nonzero().flatten()
                js = js[js + period < T]
                nat[h]["n_occ_room"] += int(js.numel())
                if js.numel() == 0:
                    continue
                pq17 = pq[ids, h, 17]
                pk17 = pk[kid, g, 17]
                for j in js.tolist():
                    t = torch.arange(j + 1, j + 1 + period)
                    delta = t - j
                    cos = torch.cos(theta[17] * delta.float() + pq17[t] - pk17)
                    t_star = int(t[int(cos.argmax())])
                    nat[h]["cos"] += float(cos.max())
                    nat[h]["p"] += float(prob[t_star, j])
                    nat[h]["logit"] += float(logits[t_star, j])
                    nat[h]["argmax"] += int(int(prob[t_star].argmax()) == j)
            # --- вставка: запросы, у которых период помещается в префикс
            qs = torch.arange(period, T, 64)
            kid = keys[0]
            best, delta = pair_over_delta(
                aq[ids[qs], h], pq[ids[qs], h], ak[kid, g], pk[kid, g], theta, scale, period,
            )
            for n, t in enumerate(qs.tolist()):
                j = t - int(delta[n])
                row = logits[t].clone()
                row[j] = best[n]
                row[t + 1 :] = float("-inf")
                p = torch.softmax(row, dim=0)
                spl[h]["n"] += 1
                spl[h]["p"] += float(p[j])
                spl[h]["logit"] += float(best[n])
                spl[h]["argmax"] += int(int(p.argmax()) == j)
                spl[h]["row_max"] += float(logits[t, : t + 1].max())
                spl[h]["delta"] += float(delta[n])
            del logits, prob
    def mean(block, key, nkey):
        out = []
        for h, b in enumerate(block):
            n = b[nkey]
            out.append({k: (b[k] / n if n else None) for k in b if k != nkey} | {"n": n, "head": h})
        return out
    return {
        "win_len": T, "n_windows": int(wins.shape[0]), "period": period,
        "key_g0": key_g0, "key_g1": key_g1,
        "present_in_windows": {show(tok, i): c for i, c in present.items()},
        "natural": mean(nat, "p", "n_occ_room"),
        "splice": mean(spl, "p", "n"),
    }


def main():
    t0 = time.time()
    scale, theta, aq, pq, ak, pk = load_tables()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    device = pick_device(None)
    calib = calibration_windows(tok, CALIB_TOKENS, 1024)
    cnt = torch.bincount(calib.flatten(), minlength=aq.shape[0])
    print(f"калибровка {int(cnt.sum())} токенов, различных {(cnt > 0).sum().item()}", flush=True)
    sets = search_sets(aq, pq, ak, pk, theta, scale, tok, device, cnt)
    refine_seen(sets, tok)
    dian = one_ids(tok, "电")
    your = one_ids(tok, " Your")
    if dian is None or your is None:
        raise SystemExit(f"не нашёл одиночные токены 电={dian}, « Your»={your}")
    wins = wikitext_windows(
        tok, "wikitext-103-raw-v1", "train", WIN_LEN, max_windows=N_WIN, max_chars=2_000_000,
    )
    # вхождения на более длинном куске того же текста
    long_ids = wikitext_windows(
        tok, "wikitext-103-raw-v1", "train", 1024, max_windows=256, max_chars=2_000_000,
    ).flatten()
    counts_long = {
        show(tok, dian): int((long_ids == dian).sum()),
        show(tok, your): int((long_ids == your).sum()),
        "tokens": int(long_ids.numel()),
    }
    print("вхождения на длинном куске", counts_long, flush=True)
    att = attention(aq, pq, ak, pk, theta, scale, tok, wins, [dian], [your])
    att["counts_long"] = counts_long
    att["natural_long"] = natural_long(aq, pq, ak, pk, theta, scale, long_ids, [dian], [your])
    res = {
        "calib_tokens": int(cnt.sum()),
        "full_vocab_max_logit": 78.88,
        "sets": sets,
        "attention": att,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("сохранено", OUT, flush=True)


if __name__ == "__main__":
    main()
