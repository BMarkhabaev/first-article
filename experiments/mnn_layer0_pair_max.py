"""Максимумы логита пары на слое 0 MNN-Pocket-0.3B.

В слое 0 запрос и ключ зависят только от id, поэтому логит любой пары и любого расстояния
считается из таблиц RoPE (см. mnn_layer0_rope.py):

    A_h(x, y, Δ) = s · Σ_m |z^q_{h,m}(x)| · |z^k_{g,m}(y)| · cos(θ_m Δ + φ^q_{h,m}(x) − φ^k_{g,m}(y)),

Δ = 0 … L−1, L = max_position_embeddings = 40960, s = 1/√64, g = h // 7.
Потолок U(x, y) = s · Σ_m |z^q| |z^k| не зависит от Δ и не меньше |A|. Перебор идёт по всем
65 536 токенам: запросы по убыванию потолка, у каждого — только ключи с U выше уже найденного
логита, для каждой такой пары — максимум по всем Δ. Пары с U ниже найденного логита не смотрятся.

Таблицы читаются из results/mnn_pocket/layer0_rope_tables.npz (fp16). Топ пар затем пересчитывается
из весов в fp32. Расхождение таблиц и весов — сотые логита.

  python mnn_layer0_pair_max.py
"""
from __future__ import annotations

import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from detlayers.common import pick_device  # noqa: E402

MODEL_DIR = ROOT / "data" / "models" / "MNN-Pocket-0.3B"
NPZ = ROOT / "results" / "mnn_pocket" / "layer0_rope_tables.npz"
OUT = ROOT / "results" / "mnn_pocket" / "layer0_pair_maxima.json"
NPOS = 40960
REP = 7


def show(tok, i: int) -> str:
    return repr(tok.decode([int(i)]))[1:-1]


def load_tables():
    z = np.load(NPZ)
    return (
        float(z["scaling"]),
        torch.from_numpy(z["theta"].astype(np.float32)),
        torch.from_numpy(z["zq_abs"].astype(np.float32)),
        torch.from_numpy(z["zq_arg"].astype(np.float32)),
        torch.from_numpy(z["zk_abs"].astype(np.float32)),
        torch.from_numpy(z["zk_arg"].astype(np.float32)),
    )


def angles(theta: torch.Tensor):
    d = torch.arange(NPOS, dtype=torch.float32)
    ang = d[:, None] * theta[None, :]
    return torch.cos(ang), torch.sin(ang)


def realize(qa, qp, ka, kp, qi, ki, C, S, scale, step=8192):
    """Максимум A по Δ и аргумент для каждой пары (qi[n], ki[n])."""
    R = qa[qi] * ka[ki]
    phi = qp[qi] - kp[ki]
    a = R * torch.cos(phi)
    b = R * torch.sin(phi)
    best = torch.full((a.shape[0],), -1e30)
    arg = torch.zeros(a.shape[0], dtype=torch.long)
    for s in range(0, C.shape[0], step):
        f = a @ C[s : s + step].T - b @ S[s : s + step].T
        v, ix = f.max(dim=1)
        take = v > best
        best = torch.where(take, v, best)
        arg = torch.where(take, ix + s, arg)
    return best * scale, arg


def ceilings(q_abs, k_abs, scale, device, chunk=4096):
    """Для каждого запроса — ключ с наибольшим потолком U и сам потолок."""
    V = q_abs.shape[0]
    u = torch.empty(V)
    arg = torch.empty(V, dtype=torch.long)
    q = q_abs.to(device)
    k = k_abs.to(device)
    for s in range(0, V, chunk):
        sc = (q[s : s + chunk] @ k.T) * scale
        v, ix = torch.max(sc, dim=1)
        u[s : s + chunk] = v.float().cpu()
        arg[s : s + chunk] = ix.cpu()
    return u, arg


def keys_above(q_abs, k_abs, scale, ids, bound, device, chunk=256):
    """Пары запросов ids с ключами, у которых U > bound."""
    q = q_abs[ids].to(device)
    k = k_abs.to(device)
    loc, key, val = [], [], []
    for s in range(0, q.shape[0], chunk):
        sc = ((q[s : s + chunk] @ k.T) * scale).float().cpu()
        rows, cols = torch.where(sc > bound)
        if rows.numel():
            loc.append(rows + s)
            key.append(cols)
            val.append(sc[rows, cols])
    if not loc:
        z = torch.empty(0, dtype=torch.long)
        return z, z, torch.empty(0)
    return torch.cat(loc), torch.cat(key), torch.cat(val)


def push(heap, score, x, y, delta, limit=25):
    item = (float(score), int(x), int(y), int(delta))
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def logit_curve(qa, qp, ka, kp, x, y, theta, scale):
    R = (qa[x] * ka[y]).double()
    phi = (qp[x] - kp[y]).double()
    th = theta.double()
    ang = torch.arange(NPOS, dtype=torch.float64)[:, None] * th[None, :] + phi[None, :]
    return scale * (R[None, :] * torch.cos(ang)).sum(-1), R, phi, th


def peaks_of(f, sep=100, n=6):
    v = f[1:-1]
    idx = torch.where((v >= f[:-2]) & (v >= f[2:]))[0] + 1
    chosen = []
    for i in torch.argsort(f[idx], descending=True).tolist():
        d = int(idx[i])
        if all(abs(d - c) >= sep for c, _ in chosen):
            chosen.append((d, float(f[d])))
        if len(chosen) >= n:
            break
    return [{"delta": d, "logit": v_} for d, v_ in chosen]


def search_head(h, qa, qp, ka, kp, C, S, theta, scale, tok, device, vocab_ids=None):
    t0 = time.time()
    u, k_at = ceilings(qa, ka, scale, device)
    x_hi = int(u.argmax())
    y_hi = int(k_at[x_hi])
    order_k = torch.argsort((qa[x_hi] @ ka.T) * scale, descending=True)
    bound = -1e30
    heap = []
    checked = 0
    pos = 0
    u_row = (qa[x_hi] @ ka.T) * scale
    while pos < order_k.numel() and float(u_row[order_k[pos]]) > bound:
        batch = order_k[pos : pos + 4000]
        pos += batch.numel()
        keep = batch[u_row[batch] > bound]
        if keep.numel() == 0:
            break
        scores, deltas = realize(qa, qp, ka, kp, torch.full((keep.numel(),), x_hi), keep, C, S, scale)
        checked += int(keep.numel())
        for s, d, y in zip(scores.tolist(), deltas.tolist(), keep.tolist()):
            push(heap, s, x_hi, y, d)
            bound = max(bound, s)
    q_order = torch.argsort(u, descending=True)
    q_order = q_order[q_order != x_hi]
    for s in range(0, q_order.numel(), 128):
        ids = q_order[s : s + 128]
        if float(u[ids[0]]) <= bound:
            break
        ids = ids[u[ids] > bound]
        loc, keys, uu = keys_above(qa, ka, scale, ids, bound, device)
        for p0 in range(0, loc.numel(), 4000):
            sl = slice(p0, p0 + 4000)
            m = uu[sl] > bound
            xs, ys = ids[loc[sl]][m], keys[sl][m]
            if xs.numel() == 0:
                continue
            scores, deltas = realize(qa, qp, ka, kp, xs, ys, C, S, scale)
            checked += int(xs.numel())
            for sc, d, x, y in zip(scores.tolist(), deltas.tolist(), xs.tolist(), ys.tolist()):
                push(heap, sc, x, y, d)
                bound = max(bound, sc)
    uniq, seen = [], set()
    for s, x, y, d in sorted(heap, reverse=True):
        if (x, y) in seen:
            continue
        seen.add((x, y))
        uniq.append({
            "logit": s, "delta": d, "query_id": int(x), "key_id": int(y),
            "ceiling": float((qa[x] @ ka[y]) * scale),
        })
        if len(uniq) == 8:
            break
    best = uniq[0]
    f, R, phi, th = logit_curve(qa, qp, ka, kp, best["query_id"], best["key_id"], theta, scale)
    def as_vocab(i):
        return int(i if vocab_ids is None else vocab_ids[int(i)])
    x_hi, y_hi = as_vocab(x_hi), as_vocab(y_hi)
    for p in uniq:
        p["query_id"], p["key_id"] = as_vocab(p["query_id"]), as_vocab(p["key_id"])
        p["query"], p["key"] = show(tok, p["query_id"]), show(tok, p["key_id"])
    contrib = (scale * R * torch.cos(th * best["delta"] + phi)).tolist()
    order_m = sorted(range(32), key=lambda m: -contrib[m])
    rec = {
        "head": h, "kv": h // REP, "pairs_checked": checked,
        "ceiling_max": float(u.max()),
        "ceiling_pair": {
            "query_id": x_hi, "key_id": y_hi,
            "query": show(tok, x_hi), "key": show(tok, y_hi),
            "ceiling": float(u.max()),
        },
        "max": best, "top_pairs": uniq, "peaks": peaks_of(f),
        "range": {"min": float(f.min()), "max": float(f.max()), "at_0": float(f[0]), "at_1": float(f[1])},
        "freq_contrib_at_max": [
            {"m": m, "contrib": contrib[m], "R": float(R[m])} for m in order_m[:8]
        ],
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"голова {h:2d}: {best['logit']:.3f}  Δ={best['delta']}  "
        f"{best['query']!r} → {best['key']!r}  пар {checked}  {rec['seconds']:.0f}s",
        flush=True,
    )
    return rec


def self_check(qa, qp, ka, kp, theta, scale):
    g = torch.Generator().manual_seed(0)
    xs = torch.randint(0, qa.shape[0], (4,), generator=g)
    ys = torch.randint(0, ka.shape[0], (4,), generator=g)
    err = 0.0
    for i in range(4):
        qc = torch.cat([qa[xs[i]] * torch.cos(qp[xs[i]]), qa[xs[i]] * torch.sin(qp[xs[i]])])
        kc = torch.cat([ka[ys[i]] * torch.cos(kp[ys[i]]), ka[ys[i]] * torch.sin(kp[ys[i]])])
        for d in (0, 1, 17, 1000):
            ang = theta * d
            c, s = torch.cos(ang), torch.sin(ang)
            a, b = kc[:32], kc[32:]
            kr = torch.cat([a * c + b * s, -a * s + b * c])
            cart = float(scale * torch.dot(qc, kr))
            form = float(scale * (qa[xs[i]] * ka[ys[i]] * torch.cos(theta * d + qp[xs[i]] - kp[ys[i]])).sum())
            err = max(err, abs(cart - form))
    print(f"сверка формулы и декартова RoPE: {err:.2e}", flush=True)
    if err > 1e-3:
        raise SystemExit("формула не сходится с декартовым скалярным произведением")


@torch.no_grad()
def refine_fp32(heads, tok):
    """Топ пар из таблиц fp16 пересчитывается проекцией весов в fp32."""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM

    ids = sorted({p["query_id"] for h in heads for p in h["top_pairs"]}
                 | {p["key_id"] for h in heads for p in h["top_pairs"]})
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32, attn_implementation="eager").eval()
    if model.config.max_position_embeddings != NPOS:
        raise SystemExit(f"контекст модели {model.config.max_position_embeddings}, в скрипте {NPOS}")
    layer = model.model.layers[0]
    att = layer.self_attn
    H, G, D = model.config.num_attention_heads, model.config.num_key_value_heads, model.config.head_dim
    x = layer.input_layernorm(model.model.embed_tokens.weight[ids].float())
    q = att.q_norm(att.q_proj(x).view(-1, H, D))
    k = att.k_norm(att.k_proj(x).view(-1, G, D))
    zq = torch.complex(q[..., : D // 2].detach(), q[..., D // 2 :].detach())
    zk = torch.complex(k[..., : D // 2].detach(), k[..., D // 2 :].detach())
    aq, pq = zq.abs(), zq.angle()
    ak, pk = zk.abs(), zk.angle()
    index = {t: i for i, t in enumerate(ids)}
    theta = model.model.rotary_emb.inv_freq.detach().double()
    scale = float(att.scaling)
    dist = torch.arange(NPOS, dtype=torch.float64)
    for hrec in heads:
        h = hrec["head"]
        g = h // REP
        refined = []
        for p in hrec["top_pairs"]:
            R = (aq[index[p["query_id"]], h] * ak[index[p["key_id"]], g]).double()
            phi = (pq[index[p["query_id"]], h] - pk[index[p["key_id"]], g]).double()
            f = scale * (R[None, :] * torch.cos(theta[None, :] * dist[:, None] + phi[None, :])).sum(-1)
            v, ix = f.max(dim=0)
            refined.append({
                **p,
                "query_piece": tok.convert_ids_to_tokens(p["query_id"]),
                "key_piece": tok.convert_ids_to_tokens(p["key_id"]),
                "logit_fp32": float(v), "delta_fp32": int(ix),
                "ceiling_fp32": float(scale * R.sum()),
                "m17_fp32": float(scale * R[17]),
            })
        refined.sort(key=lambda r: -r["logit_fp32"])
        hrec["top_pairs"] = refined
        hrec["max_fp32"] = refined[0]
        print(
            f"fp32 голова {h:2d}: {refined[0]['logit_fp32']:.3f}  Δ={refined[0]['delta_fp32']}  "
            f"{refined[0]['query_piece']} → {refined[0]['key_piece']}",
            flush=True,
        )


def main():
    if not NPZ.exists():
        raise SystemExit(f"нет таблиц {NPZ}; сначала python mnn_layer0_rope.py")
    scale, theta, aq, pq, ak, pk = load_tables()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    self_check(aq[:, 0], pq[:, 0], ak[:, 0], pk[:, 0], theta, scale)
    device = pick_device(None)
    C, S = angles(theta)
    heads = []
    for h in range(aq.shape[1]):
        g = h // REP
        heads.append(search_head(h, aq[:, h], pq[:, h], ak[:, g], pk[:, g], C, S, theta, scale, tok, device))
    refine_fp32(heads, tok)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "model": "MNN-Pocket-0.3B", "layer": 0, "vocab": int(aq.shape[0]),
        "delta": [0, NPOS - 1], "scale": scale,
        "note": "Максимум логита A(x, y, Δ) до softmax по всему словарю и по Δ внутри контекста.",
        "heads": heads,
    }, ensure_ascii=False, indent=1))
    print("сохранено", OUT)


if __name__ == "__main__":
    main()
