#!/usr/bin/env python3
"""
train_lstm.py - Treina e testa um LSTM para prever o nível da água a 6h e 12h,
usando o dataset gerado por build_dataset.py.

Uso:
    python train_lstm.py --data dataset.csv --out-dir resultados

Principais opções:
    --lookback-h 48     janela de histórico (horas) que o LSTM enxerga
    --stride 4          passo dentro da janela (4 = um ponto por hora)
    --hidden 64 --layers 2 --dropout 0.2
    --features ...      colunas usadas na sequência (padrão: conjunto compacto
                        + todas as colunas up_* e rain_* se existirem)

O que o modelo prevê: a VARIAÇÃO do nível (y_delta_{H}h) para cada horizonte H.
O nível previsto é  nível_atual + variação_prevista.  Prever a variação (e não o
nível absoluto) ajuda o modelo a lidar com cheias maiores do que as vistas no
treino.

Saídas em --out-dir: modelo (.pt), métricas (.json), previsões (.csv) e figura.
Requer: torch, numpy, pandas, matplotlib.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

STEP_MIN = 15  # resolução da grade do dataset


# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------
DEFAULT_BASE_FEATURES = [
    "level", "delta_1h", "delta_3h", "delta_6h", "max_7d", "above_base_30d",
    "doy_sin", "doy_cos", "hod_sin", "hod_cos",
]


def pick_features(df, requested):
    if requested:
        cols = requested
    else:
        cols = [c for c in DEFAULT_BASE_FEATURES if c in df.columns]
        cols += [c for c in df.columns if c.startswith(("up_", "rain_"))]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Colunas não encontradas no dataset: {missing}")
    return cols


def build_windows(df, span, split_codes):
    """Índices (posição) do fim de cada janela válida: sem lacunas e dentro de um único split."""
    t = (df.index.values.astype("datetime64[s]").astype("int64"))
    n = len(df)
    end = np.arange(span, n)
    contiguous = (t[end] - t[end - span]) == span * STEP_MIN * 60
    same_split = split_codes[end] == split_codes[end - span]
    return end[contiguous & same_split]


class Batcher:
    """Monta lotes (B, L, F) por indexação, sem materializar todas as janelas na memória."""

    def __init__(self, X, Y, W, ends, span, stride, device):
        self.X, self.Y, self.W = X, Y, W
        self.ends = ends
        self.offsets = np.arange(-span, 1, stride)  # (L,)
        self.device = device

    def __len__(self):
        return len(self.ends)

    def get(self, sel):
        idx = self.ends[sel][:, None] + self.offsets[None, :]
        x = self.X[idx]
        return (x.to(self.device), self.Y[self.ends[sel]].to(self.device),
                self.W[self.ends[sel]].to(self.device))

    def iterate(self, batch_size, shuffle, rng=None):
        order = np.arange(len(self.ends))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            yield self.get(order[i:i + batch_size])


# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, n_feat, n_out, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])  # estado do último passo de tempo


def weighted_huber(pred, target, w, delta=1.0):
    loss = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=delta).mean(dim=1)
    return (loss * w).sum() / w.sum()


@torch.no_grad()
def predict(model, batcher, batch_size=1024):
    model.eval()
    outs = []
    for x, _, _ in batcher.iterate(batch_size, shuffle=False):
        outs.append(model(x).cpu())
    return torch.cat(outs).numpy()


def run_epoch(model, batcher, opt, batch_size, rng, clip):
    model.train()
    tot, n = 0.0, 0
    for x, y, w in batcher.iterate(batch_size, shuffle=True, rng=rng):
        opt.zero_grad()
        loss = weighted_huber(model(x), y, w)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        tot += loss.item() * len(x)
        n += len(x)
    return tot / n


@torch.no_grad()
def eval_loss(model, batcher, batch_size=1024):
    model.eval()
    tot, n = 0.0, 0
    for x, y, w in batcher.iterate(batch_size, shuffle=False):
        tot += weighted_huber(model(x), y, w).item() * len(x)
        n += len(x)
    return tot / n


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def nse(obs, sim):
    """Nash-Sutcliffe: 1 = perfeito; 0 = tão bom quanto prever a média."""
    return 1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(obs, sim):
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def flood_scores(obs, sim, thr):
    o, s = obs >= thr, sim >= thr
    tp, fp, fn = int((o & s).sum()), int((~o & s).sum()), int((o & ~s).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else float("nan")
    csi = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1, csi=csi)


def metrics(obs, sim, thr):
    m = dict(
        n=int(len(obs)),
        rmse=float(np.sqrt(np.mean((obs - sim) ** 2))),
        mae=float(np.mean(np.abs(obs - sim))),
        nse=float(nse(obs, sim)),
        kge=float(kge(obs, sim)),
    )
    hi = obs >= thr
    if hi.sum() > 1:
        m["rmse_acima_limiar"] = float(np.sqrt(np.mean((obs[hi] - sim[hi]) ** 2)))
        m["vies_acima_limiar"] = float(np.mean(sim[hi] - obs[hi]))  # <0 = subestima cheias
    m.update(flood_scores(obs, sim, thr))
    return m


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset.csv")
    ap.add_argument("--out-dir", default="resultados")
    ap.add_argument("--features", nargs="*", default=None)
    ap.add_argument("--lookback-h", type=float, default=48)
    ap.add_argument("--stride", type=int, default=4, help="passo na janela, em unidades de 15 min")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--flood-threshold", type=float, default=19.0)
    ap.add_argument("--flood-weight", type=float, default=5.0,
                    help="peso das amostras que antecedem inundação (compensa o desbalanceamento)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- dados ----
    df = pd.read_csv(a.data, index_col=0, parse_dates=True).sort_index()
    horizons = sorted(int(c.split("_")[2][:-1]) for c in df.columns if c.startswith("y_delta_"))
    ycols = [f"y_delta_{H}h" for H in horizons]
    feats = pick_features(df, a.features)
    print(f"[dados] {len(df)} linhas | {len(feats)} features | horizontes {horizons} h | device={device}")
    print(f"[features] {feats}")

    split = df["split"].map({"train": 0, "val": 1, "test": 2}).values
    tr = split == 0

    # chuva: log1p para reduzir assimetria
    Xdf = df[feats].copy()
    for c in feats:
        if c.startswith("rain_"):
            Xdf[c] = np.log1p(Xdf[c].clip(lower=0))
    mu, sd = Xdf[tr].mean(), Xdf[tr].std().replace(0, 1)
    X = torch.tensor(((Xdf - mu) / sd).values, dtype=torch.float32)

    ysd = df.loc[tr, ycols].std().values  # só escala, sem centralizar (delta ~ 0)
    Y = torch.tensor(df[ycols].values / ysd, dtype=torch.float32)

    # pesos: amostras que antecedem inundação valem mais
    fl_col = f"y_flood_{max(horizons)}h"
    flood = df[fl_col].values if fl_col in df.columns else (df["y_max_%dh" % max(horizons)] >= a.flood_threshold).values
    W = torch.tensor(1.0 + (a.flood_weight - 1.0) * flood, dtype=torch.float32)

    span = int(round(a.lookback_h * 60 / STEP_MIN))
    span -= span % a.stride
    seq_len = span // a.stride + 1
    ends = build_windows(df, span, split)
    batchers = {}
    for name, code in (("train", 0), ("val", 1), ("test", 2)):
        e = ends[split[ends] == code]
        batchers[name] = Batcher(X, Y, W, e, span, a.stride, device)
        print(f"[janelas] {name}: {len(e)} (sequência de {seq_len} passos x {len(feats)} features)")

    # ---- modelo ----
    model = LSTMForecaster(len(feats), len(horizons), a.hidden, a.layers, a.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    print(f"[modelo] {sum(p.numel() for p in model.parameters())} parâmetros")

    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        trl = run_epoch(model, batchers["train"], opt, a.batch_size, rng, clip=1.0)
        val = eval_loss(model, batchers["val"])
        sched.step(val)
        hist.append((trl, val))
        flag = ""
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = " *"
        else:
            bad += 1
        print(f"  época {ep:3d} | treino {trl:.4f} | val {val:.4f} | lr {opt.param_groups[0]['lr']:.1e} "
              f"| {time.time() - t0:5.0f}s{flag}")
        if bad >= a.patience:
            print("  early stopping")
            break
    model.load_state_dict(best_state)

    # ---- avaliação ----
    results, pred_frames = {}, []
    for name in ("val", "test"):
        b = batchers[name]
        pred = predict(model, b) * ysd                       # variação prevista (m)
        idx = df.index[b.ends]
        lvl = df["level"].values[b.ends]
        frame = pd.DataFrame(index=idx)
        frame["split"] = name
        frame["level_t"] = lvl
        results[name] = {}
        for k, H in enumerate(horizons):
            obs = df[f"y_level_{H}h"].values[b.ends]
            sim = lvl + pred[:, k]
            frame[f"obs_{H}h"], frame[f"lstm_{H}h"], frame[f"persist_{H}h"] = obs, sim, lvl
            results[name][f"{H}h"] = {
                "lstm": metrics(obs, sim, a.flood_threshold),
                "persistencia": metrics(obs, lvl, a.flood_threshold),
            }
        pred_frames.append(frame)

    preds = pd.concat(pred_frames)
    preds.index.name = "timestamp_gmt-3 (instante da previsão)"
    preds.to_csv(os.path.join(a.out_dir, "previsoes.csv"), float_format="%.4f")

    with open(os.path.join(a.out_dir, "metricas.json"), "w") as f:
        json.dump(results, f, indent=2)
    torch.save({"state_dict": best_state, "features": feats, "mu": mu.to_dict(), "sd": sd.to_dict(),
                "ysd": ysd.tolist(), "horizons": horizons, "span": span, "stride": a.stride,
                "args": vars(a)}, os.path.join(a.out_dir, "lstm.pt"))

    # ---- relatório no terminal ----
    for name in ("val", "test"):
        print(f"\n=== {name.upper()} (limiar de inundação = {a.flood_threshold} m) ===")
        for H in horizons:
            for who in ("lstm", "persistencia"):
                m = results[name][f"{H}h"][who]
                print(f"  {H:2d}h {who:12s} RMSE={m['rmse']:.3f} m  MAE={m['mae']:.3f} m  NSE={m['nse']:.3f}  "
                      f"KGE={m['kge']:.3f}  RMSE>limiar={m.get('rmse_acima_limiar', float('nan')):.3f}  "
                      f"viés>limiar={m.get('vies_acima_limiar', float('nan')):+.3f}  "
                      f"P={m['precision']:.2f} R={m['recall']:.2f} CSI={m['csi']:.2f}")

    # ---- figura ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(horizons) + 1, 1, figsize=(12, 3.2 * (len(horizons) + 1)))
        ax[0].plot([h[0] for h in hist], label="treino")
        ax[0].plot([h[1] for h in hist], label="validação")
        ax[0].set_title("Curva de aprendizado (Huber ponderada)")
        ax[0].set_xlabel("época"); ax[0].legend()
        te = preds[preds["split"] == "test"]
        te = te.reindex(pd.date_range(te.index.min(), te.index.max(), freq="15min"))  # NaN = lacuna
        for k, H in enumerate(horizons):
            t_target = te.index + pd.Timedelta(hours=H)  # eixo = instante previsto
            ax[k + 1].plot(t_target, te[f"obs_{H}h"], "k", lw=1.2, label="observado")
            ax[k + 1].plot(t_target, te[f"lstm_{H}h"], "C3", lw=1, label="LSTM")
            ax[k + 1].plot(t_target, te[f"persist_{H}h"], "C0", lw=0.8, alpha=0.6, label="persistência")
            ax[k + 1].axhline(a.flood_threshold, color="gray", ls="--", lw=0.8)
            ax[k + 1].set_title(f"Teste - previsão a {H} h"); ax[k + 1].set_ylabel("nível (m)")
            ax[k + 1].legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "teste.png"), dpi=130)
    except Exception as e:  # figura é opcional
        print("[aviso] figura não gerada:", e)

    print(f"\n[ok] resultados em {a.out_dir}/ (lstm.pt, metricas.json, previsoes.csv, teste.png)")


if __name__ == "__main__":
    main()