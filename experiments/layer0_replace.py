"""Замены внимания слоя 0, которые возвращают отброшенные слагаемые.

Прошлая замена s = P(Δ) + β(y) выкидывала запрос. Здесь те же окна, но лестница
из точного разложения (любые средние qm, km; равенство билинейное):

    s(q, k) = s(qm, km) + s(qm, k̃) + s(q̃, km) + s(q̃, k̃)

  pos         — только средние: расстояние
  key         — средний запрос, полный ключ: расстояние и токен ключа, с зависимостью от Δ
  three       — без парного члена
  three_same  — three плюс одна добавка, если ключ совпал с запросом
  freqR       — three плюс парный член только на R частотах RoPE с самой большой энергией отклонений
  crossR      — three плюс парный член в R направлениях перекрёстной ковариации запроса и ключа
  exact       — исходные q и k

v и выходная проекция не меняются. Выбор замены — по косинусу выхода на отложенных окнах.
Тест модели — WikiText-2 и Github.

  python layer0_replace.py --model pocket0.3b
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
from layer0_patterns import collect_code, cosine_kl, take, true_scores, true_v  # noqa: E402
from table_attention import attach_tap, layer0_tables  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import repeat_kv  # noqa: E402

FREQS = (1, 2, 4, 8, 12, 16, 24)
CROSSES = (1, 2, 4, 8, 16)
COST = {
    "pos": 0, "key": 1, "three": 2, "three_same": 3,
    **{f"freq{r}": 10 + i for i, r in enumerate(FREQS)},
    **{f"cross{r}": 20 + i for i, r in enumerate(CROSSES)},
    "exact": 100,
}


class Scorer:
    def __init__(self, q, k, mq, mk, theta, scale):
        self.q, self.k = q.float(), k.float()
        self.H, self.D = q.shape[1], q.shape[2]
        self.G = k.shape[1]
        self.rep = self.H // self.G
        self.M = self.D // 2
        self.theta = theta.double()
        self.scale = float(scale)
        self.mq = mq.float()
        self.mk = mk.float().repeat_interleave(self.rep, 0)
        self.freq_keep = {}
        self.cross_u = {}
        self.cross_v = {}
        self.gamma = torch.zeros(self.H)
        self.freq_share = {}
        self.cross_share = {}

    def fit(self, windows):
        H, D, M = self.H, self.D, self.M
        n = 0
        sq = torch.zeros(H, D, dtype=torch.float64)
        sk = torch.zeros(self.G, D, dtype=torch.float64)
        for w in windows:
            sq += self.q[w].double().sum(0)
            sk += self.k[w].double().sum(0)
            n += w.shape[0]
        mq, mk = sq / n, sk / n
        self.mq = mq.float()
        self.mk = mk.float().repeat_interleave(self.rep, 0)
        eq = torch.zeros(H, M, dtype=torch.float64)
        ek = torch.zeros(self.G, M, dtype=torch.float64)
        C = torch.zeros(H, D, D, dtype=torch.float64)
        for w in windows:
            dq = self.q[w].double() - mq
            dk = self.k[w].double() - mk
            eq += (dq[..., :M] ** 2 + dq[..., M:] ** 2).sum(0)
            ek += (dk[..., :M] ** 2 + dk[..., M:] ** 2).sum(0)
            dkh = dk.repeat_interleave(self.rep, 1)
            for h in range(H):
                C[h] += dq[:, h].T @ dkh[:, h]
        energy = eq * ek.repeat_interleave(self.rep, 0)
        order = energy.argsort(-1, descending=True)
        total_e = energy.sum(-1).clamp_min(1e-30)
        for r in FREQS:
            keep = torch.zeros(H, M, dtype=torch.bool)
            keep.scatter_(1, order[:, :r], True)
            self.freq_keep[r] = keep
            self.freq_share[r] = float((energy.gather(1, order[:, :r]).sum(-1) / total_e).mean())
        shares = []
        U = torch.zeros(H, D, D, dtype=torch.float64)
        V = torch.zeros(H, D, D, dtype=torch.float64)
        S = torch.zeros(H, D, dtype=torch.float64)
        for h in range(H):
            u, s, vh = torch.linalg.svd(C[h], full_matrices=True)
            U[h], S[h], V[h] = u, s, vh.T
            ss = (s ** 2).sum().clamp_min(1e-30)
            shares.append(s ** 2 / ss)
        shares = torch.stack(shares)
        for r in CROSSES:
            self.cross_u[r] = U[:, :, :r].float()
            self.cross_v[r] = V[:, :, :r].float()
            self.cross_share[r] = float(shares[:, :r].sum(-1).mean())

    def _rot(self, x):
        M = self.M
        pos = torch.arange(x.shape[0], dtype=torch.float64)
        ang = pos[:, None] * self.theta[None, :]
        c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
        a, b = x[..., :M].double(), x[..., M:].double()
        return torch.cat([a * c - b * s, a * s + b * c], -1)

    def _dot(self, q, k):
        return torch.einsum("thd,shd->hts", q, k).float() * self.scale

    def _mask_freq(self, dev, keep):
        M = self.M
        return torch.cat([dev[..., :M] * keep, dev[..., M:] * keep], -1)

    def _proj(self, dev, basis):
        coeff = torch.einsum("thd,hdr->thr", dev, basis)
        return torch.einsum("thr,hdr->thd", coeff, basis)

    def _parts(self, ids):
        q = self.q[ids]
        k = self.k[ids].repeat_interleave(self.rep, 1)
        T = ids.shape[0]
        qm = self.mq[None].expand(T, -1, -1)
        km = self.mk[None].expand(T, -1, -1)
        return q, k, qm, km

    def _three(self, q, k, qm, km):
        rq, rk, rqm, rkm = self._rot(q), self._rot(k), self._rot(qm), self._rot(km)
        return self._dot(rqm, rk) + self._dot(rq, rkm) - self._dot(rqm, rkm)

    def _finish(self, s):
        T = s.shape[-1]
        pos = torch.arange(T)
        return s.masked_fill(pos[None, None, :] > pos[None, :, None], float("-inf"))

    def scores_one(self, ids, mode):
        q, k, qm, km = self._parts(ids)
        if mode == "pos":
            s = self._dot(self._rot(qm), self._rot(km))
        elif mode == "key":
            s = self._dot(self._rot(qm), self._rot(k))
        elif mode == "query":
            s = self._dot(self._rot(q), self._rot(km))
        elif mode == "exact":
            s = self._dot(self._rot(q), self._rot(k))
        elif mode == "three":
            s = self._three(q, k, qm, km)
        elif mode == "three_same":
            s = self._three(q, k, qm, km)
            pos = torch.arange(ids.shape[0])
            same = (ids[:, None] == ids[None, :]) & (pos[:, None] > pos[None, :])
            s = s + self.gamma[:, None, None] * same.float()
        elif mode.startswith("freq"):
            r = int(mode[4:])
            s = self._three(q, k, qm, km)
            dq = self._mask_freq(q - qm, self.freq_keep[r])
            dk = self._mask_freq(k - km, self.freq_keep[r])
            s = s + self._dot(self._rot(dq), self._rot(dk))
        elif mode.startswith("cross"):
            r = int(mode[5:])
            s = self._three(q, k, qm, km)
            dq = self._proj(q - qm, self.cross_u[r])
            dk = self._proj(k - km, self.cross_v[r])
            s = s + self._dot(self._rot(dq), self._rot(dk))
        else:
            raise ValueError(mode)
        return s

    def scores(self, ids, mode):
        if isinstance(mode, str):
            s = self.scores_one(ids, mode)
        else:
            s = torch.empty(self.H, ids.shape[0], ids.shape[0])
            for name in dict.fromkeys(mode):
                part = self.scores_one(ids, name)
                for h, m in enumerate(mode):
                    if m == name:
                        s[h] = part[h]
        return self._finish(s)


def head_cosine(scorer, windows, true, vs, mode):
    cos = []
    for w, s_true, v in zip(windows, true, vs):
        c, _ = cosine_kl(s_true, scorer.scores(w, mode), v)
        cos.append(c)
    return torch.stack(cos).mean(0)


class MixAttn(torch.nn.Module):
    def __init__(self, orig, tap, scorer, mode):
        super().__init__()
        self.orig, self.tap, self.scorer = orig, tap, scorer
        self.mode = mode
        self.head_dim = orig.head_dim
        self.groups = orig.num_key_value_groups

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        o = self.orig
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        v = repeat_kv(o.v_proj(hidden_states).view(shape).transpose(1, 2), self.groups)
        ids = self.tap.ids
        outs = []
        for b in range(hidden_states.shape[0]):
            logits = self.scorer.scores(ids[b].detach().cpu().long(), self.mode)
            a = torch.softmax(logits, -1).to(v.device)
            outs.append(a @ v[b].float())
        out = torch.stack(outs).to(hidden_states.dtype).transpose(1, 2).reshape(*hidden_states.shape[:-1], -1)
        return o.o_proj(out), None


def choose(cos_by, threshold):
    modes = sorted(COST, key=COST.get)
    picked = []
    for h in range(cos_by["exact"].numel()):
        best = "exact"
        for name in modes:
            if float(cos_by[name][h]) >= threshold:
                best = name
                break
        picked.append(best)
    return picked


def pack(res):
    return {k: res[k] for k in ("ppl_teacher", "ppl", "kl", "top1_agree", "rel_err_final", "tokens")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pocket0.3b")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--fit", type=int, default=6)
    ap.add_argument("--dev", type=int, default=2)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", default="", help="через запятую: посчитать только эти замены, например freq12,freq24")
    args = ap.parse_args()
    t0 = time.time()
    device = pick_device(args.device)
    print(f"модель {args.model}, устройство {device}", flush=True)
    model, tok = load_model(args.model, device, "fp32")
    att = model.model.layers[0].self_attn
    seq = args.seq
    en = list(calibration_windows(tok, (args.fit + args.dev) * seq, seq))
    en_fit, en_dev = take(en, 0, args.fit), take(en, args.fit, args.fit + args.dev)
    en_test = list(wikitext_windows(tok, "wikitext-2-raw-v1", "test", seq, max_windows=args.test))
    code = collect_code(tok, seq, args.fit + args.dev + args.test)
    code_fit = take(code, 0, args.fit)
    code_dev = take(code, args.fit, args.fit + args.dev)
    code_test = take(code, args.fit + args.dev, args.fit + args.dev + args.test)
    fit_w, dev_w = en_fit + code_fit, en_dev + code_dev
    print(f"окна: обучение {len(fit_w)}, выбор {len(dev_w)}, тест {len(en_test)}+{len(code_test)}", flush=True)

    q, k, _ = layer0_tables(model)
    theta = model.model.rotary_emb.inv_freq.detach().float().cpu().double()
    scorer = Scorer(q, k, q.mean(0), k.mean(0), theta, att.scaling)
    print("разложение по окнам подбора", flush=True)
    scorer.fit(fit_w)
    print("доля энергии частот " + ", ".join(f"{r}:{scorer.freq_share[r]:.2f}" for r in FREQS), flush=True)
    print("доля перекрёстной ковариации " + ", ".join(f"{r}:{scorer.cross_share[r]:.2f}" for r in CROSSES), flush=True)

    s_true = true_scores(model, fit_w[0])
    s_hat = scorer.scores(fit_w[0], "exact")
    pos = torch.arange(seq)
    causal = pos[None, :] <= pos[:, None]
    err = (s_true - s_hat).abs()[:, causal].max().item()
    print(f"сверка точной формулы, макс. ошибка логита {err:.2e}", flush=True)
    if err > 1e-3:
        raise SystemExit("формула не совпала с моделью")

    num, den = torch.zeros(scorer.H), torch.zeros(scorer.H)
    for w in fit_w:
        base = scorer.scores_one(w, "three")
        resid = true_scores(model, w) - base
        pos = torch.arange(w.shape[0])
        same = (w[:, None] == w[None, :]) & (pos[:, None] > pos[None, :])
        finite = torch.isfinite(base)
        num += (resid * same * finite).sum((-1, -2))
        den += (same * finite).sum()
    scorer.gamma = (num / den.clamp_min(1)).float()
    print("γ совпадения токенов " + ", ".join(f"{float(g):+.2f}" for g in scorer.gamma), flush=True)

    modes = ["pos", "key", "query", "three", "three_same"]
    modes += [f"freq{r}" for r in FREQS] + [f"cross{r}" for r in CROSSES] + ["exact"]
    print("косинус на отложенных окнах", flush=True)
    dev_true = [(true_scores(model, w), true_v(model, w)) for w in dev_w]
    dev_s, dev_v = zip(*dev_true)
    cos_dev = {}
    for name in modes:
        c = head_cosine(scorer, dev_w, dev_s, dev_v, name)
        cos_dev[name] = c
        print(f"  {name:12} среднее {float(c.mean()):.3f}  по головам " +
              " ".join(f"{float(x):.2f}" for x in c), flush=True)

    picked = choose(cos_dev, 0.98)
    print("выбор при пороге 0,98: " + ", ".join(f"{h}:{m}" for h, m in enumerate(picked)), flush=True)

    # в тест модели идут точки лестницы, где средний косинус заметно растёт, плюс точная и сборная
    ladder = ["key", "three", "three_same"] + [f"freq{r}" for r in FREQS]
    run_names = []
    best = 0.0
    for name in ladder:
        m = float(cos_dev[name].mean())
        if name in ("key", "three", "three_same") or m >= best + 0.015:
            run_names.append(name)
            best = max(best, m)
    best_freq = max(FREQS, key=lambda r: float(cos_dev[f"freq{r}"].mean()))
    if f"freq{best_freq}" not in run_names and float(cos_dev[f"freq{best_freq}"].mean()) >= float(cos_dev["three"].mean()) + 0.02:
        run_names.append(f"freq{best_freq}")
    best_cross = max(CROSSES, key=lambda r: float(cos_dev[f"cross{r}"].mean()))
    if float(cos_dev[f"cross{best_cross}"].mean()) >= max(best, float(cos_dev[f"freq{best_freq}"].mean())) + 0.01:
        run_names.append(f"cross{best_cross}")
    run_names += ["mixed", "exact"]
    if args.only:
        run_names = [n for n in args.only.split(",") if n]

    tap = attach_tap(model)
    module = MixAttn(att, tap, scorer, "exact")
    rep = Replacement(model)
    rep.add(0, "self_attn", module)
    test_true = {
        "en": [(true_scores(model, w), true_v(model, w)) for w in en_test],
        "code": [(true_scores(model, w), true_v(model, w)) for w in code_test],
    }

    def run_mode(name, mode):
        module.mode = mode
        out = {"cosine_dev": round(float(cos_dev[name].mean()) if name != "mixed" else
                                    torch.tensor([cos_dev[m][h] for h, m in enumerate(picked)]).mean().item(), 3)}
        for domain, wins in (("en", en_test), ("code", code_test)):
            ts, vs = zip(*test_true[domain])
            c = head_cosine(scorer, wins, ts, vs, mode)
            print(f"модель: {name}, {domain}", flush=True)
            lm = compare_lm(model, rep, torch.stack(list(wins)), device, bs=1)
            out[domain] = pack(lm) | {"cosine": round(float(c.mean()), 3)}
            print(f"  PPL {out[domain]['ppl_teacher']:.1f} → {out[domain]['ppl']:.1f}  "
                  f"KL {out[domain]['kl']:.4f}  top1 {out[domain]['top1_agree']:.3f}  "
                  f"косинус {out[domain]['cosine']:.3f}", flush=True)
        return out

    lm = {}
    for name in run_names:
        mode = picked if name == "mixed" else name
        if name == "mixed":
            cos_dev["mixed"] = torch.tensor([cos_dev[m][h] for h, m in enumerate(picked)])
        lm[name] = run_mode(name, mode)

    heads = []
    for h, m in enumerate(picked):
        heads.append({
            "head": h, "mode": m,
            "cosine_dev": {name: round(float(cos_dev[name][h]), 3) for name in modes},
        })
    res = {
        "model": args.model,
        "freq_energy_share": {str(r): round(scorer.freq_share[r], 3) for r in FREQS},
        "cross_cov_share": {str(r): round(scorer.cross_share[r], 3) for r in CROSSES},
        "gamma": [round(float(g), 3) for g in scorer.gamma],
        "logit_err_exact": err,
        "picked_0.98": picked,
        "heads": heads,
        "lm": lm,
        "seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "results" / args.model / "heads"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ("layer0_replace_extra.json" if args.only else "layer0_replace.json")
    dest.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"сохранено {dest} за {res['seconds']} с", flush=True)


if __name__ == "__main__":
    main()
