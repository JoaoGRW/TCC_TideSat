#!/usr/bin/env python3
"""
build_dataset.py - Gera o dataset de treino para previsão de nível (6h/12h)
a partir do CSV bruto da estação (formato: year, month, day, hour, minute,
second, water level), com opção de incluir estações a montante e chuva.

Uso mínimo:
    python build_dataset.py --level est3_nivel_agua_gmt-3.csv --out dataset.csv

Uso completo (exemplo):
    python build_dataset.py \
        --level est3_nivel_agua_gmt-3.csv \
        --upstream encantado=encantado.csv muçum=mucum.csv \
        --rain bacia_imerg=chuva_imerg.csv@utc \
        --flood-threshold 19.0 \
        --out dataset.csv

Arquivos extras (--upstream / --rain) aceitam dois formatos:
    1) mesmo formato da estação (comentário '%', 6 colunas de data/hora + valor)
    2) CSV com cabeçalho 'timestamp,value'
Se o arquivo estiver em UTC, acrescente '@utc' ao caminho (será convertido
para GMT-3, o fuso da estação).

Regra de ouro: toda feature em t usa apenas informação até t (sem vazamento).
Todos os alvos olham para frente (t + horizonte).
"""
import argparse
import numpy as np
import pandas as pd

STEP = pd.Timedelta("15min")
STEPS_PER_HOUR = 4


# --------------------------------------------------------------------------
# Leitura
# --------------------------------------------------------------------------
def read_series(path: str, utc: bool = False) -> pd.Series:
    """Lê uma série temporal nos formatos aceitos e devolve pd.Series (GMT-3)."""
    with open(path, encoding="utf-8") as f:
        first = f.readline().strip().lower()
    if "timestamp" in first:
        df = pd.read_csv(path)
        ts = pd.to_datetime(df.iloc[:, 0])
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=ts)
    else:
        df = pd.read_csv(
            path, comment="%", header=None, skipinitialspace=True,
            names=["year", "month", "day", "hour", "minute", "second", "value"],
        )
        ts = pd.to_datetime(df[["year", "month", "day", "hour", "minute", "second"]])
        s = pd.Series(df["value"].values, index=ts)
    if utc:
        s.index = s.index - pd.Timedelta(hours=3)  # UTC -> GMT-3
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s.name = "value"
    return s


def to_grid(s: pd.Series, how: str = "mean", max_interp_steps: int = 4) -> pd.Series:
    """Reamostra para grade de 15 min. Interpola só lacunas curtas (<= 1h)."""
    s = s.resample("15min").mean() if how == "mean" else s.resample("15min").sum(min_count=1)
    if how == "mean":
        s = s.interpolate(limit=max_interp_steps, limit_area="inside")
    return s


def roll(s: pd.Series, hours: float, func: str, min_frac: float = 0.8):
    n = int(hours * STEPS_PER_HOUR)
    return getattr(s.rolling(n, min_periods=max(1, int(n * min_frac))), func)()


# --------------------------------------------------------------------------
# Features de nível (usadas para a estação alvo e para estações a montante)
# --------------------------------------------------------------------------
def level_features(h: pd.Series, prefix: str = "", full: bool = True) -> pd.DataFrame:
    p = prefix
    out = {f"{p}level": h}
    windows = [1, 3, 6, 12, 24] if full else [1, 3, 6]
    for w in windows:
        n = w * STEPS_PER_HOUR
        delta = h - h.shift(n)
        out[f"{p}delta_{w}h"] = delta              # variação em metros
        out[f"{p}rate_{w}h"] = delta / w           # taxa de crescimento em m/h
    # aceleração: mudança da taxa de 1h ao longo da última hora (m/h²)
    r1 = (h - h.shift(STEPS_PER_HOUR))
    out[f"{p}accel_1h"] = r1 - r1.shift(STEPS_PER_HOUR)
    if full:
        for w in (6, 24, 72):
            out[f"{p}mean_{w}h"] = roll(h, w, "mean")
            out[f"{p}std_{w}h"] = roll(h, w, "std")
            out[f"{p}max_{w}h"] = roll(h, w, "max")
            out[f"{p}min_{w}h"] = roll(h, w, "min")
        # umidade antecedente do rio: máximo dos últimos 7 dias e anomalia
        # em relação à mediana de 30 dias (nível "de base")
        out[f"{p}max_7d"] = roll(h, 24 * 7, "max", 0.5)
        out[f"{p}above_base_30d"] = h - roll(h, 24 * 30, "median", 0.25)
        # tempo desde o último pico local alto (horas) -> fase da onda de cheia
        out[f"{p}time_since_max_24h"] = (
            h.rolling(24 * STEPS_PER_HOUR, min_periods=24 * STEPS_PER_HOUR)
            .apply(lambda x: (len(x) - 1 - np.argmax(x)) / STEPS_PER_HOUR, raw=True)
        )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Features de chuva
# --------------------------------------------------------------------------
def rain_features(r: pd.Series, name: str, k_api: float = 0.9) -> pd.DataFrame:
    """
    r: chuva (mm) acumulada por passo de tempo, índice = FIM do intervalo.
    Gera acumulados (1-72h), intensidade máxima e índice de precipitação
    antecedente (API, decaimento diário k).
    """
    r_h = r.resample("1h", closed="right", label="right").sum(min_count=1)
    feats = {}
    for w in (1, 3, 6, 12, 24):
        feats[f"rain_{name}_sum_{w}h"] = r_h.rolling(w, min_periods=max(1, int(w * 0.8))).sum()
    feats[f"rain_{name}_max1h_24h"] = r_h.rolling(24, min_periods=19).max()
    # API: API_t = k^(1/24) * API_{t-1} + chuva_t  (passo horário)
    kh = k_api ** (1 / 24)
    api, prev = [], 0.0
    for v in r_h.fillna(0.0).values:
        prev = kh * prev + v
        api.append(prev)
    feats[f"rain_{name}_api"] = pd.Series(api, index=r_h.index)
    df = pd.DataFrame(feats)
    # leva para a grade de 15 min usando só o último valor horário já fechado
    grid = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    return df.reindex(grid, method="ffill", limit=STEPS_PER_HOUR)


# --------------------------------------------------------------------------
# Alvos (olham para o futuro)
# --------------------------------------------------------------------------
def add_targets(df: pd.DataFrame, h: pd.Series, horizons, threshold=None):
    for H in horizons:
        n = H * STEPS_PER_HOUR
        fut = h.shift(-n)
        df[f"y_level_{H}h"] = fut                         # nível absoluto em t+H
        df[f"y_delta_{H}h"] = fut - h                     # variação até t+H (recomendado)
        # pico dentro de (t, t+H]
        fwd_max = h.iloc[::-1].rolling(n, min_periods=n).max().iloc[::-1].shift(-1)
        df[f"y_max_{H}h"] = fwd_max
        if threshold is not None:
            df[f"y_flood_{H}h"] = (fwd_max >= threshold).astype(float).where(fwd_max.notna())
    return df


# --------------------------------------------------------------------------
# Divisão temporal com "purga" (evita vazamento entre treino/val/teste)
# --------------------------------------------------------------------------
def add_split(df, train_end, val_end, purge_hours):
    purge = pd.Timedelta(hours=purge_hours)
    te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    split = pd.Series("test", index=df.index)
    split[df.index < ve] = "val"
    split[df.index < te] = "train"
    # remove janelas de fronteira
    drop = ((df.index >= te - purge) & (df.index < te + purge)) | \
           ((df.index >= ve - purge) & (df.index < ve + purge))
    df["split"] = split
    return df[~drop]


# --------------------------------------------------------------------------
def parse_extra(specs):
    items = []
    for sp in specs or []:
        name, path = sp.split("=", 1)
        utc = path.endswith("@utc")
        items.append((name, path.replace("@utc", ""), utc))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, help="CSV bruto da estação alvo (Estrela)")
    ap.add_argument("--upstream", nargs="*", help="nome=arquivo.csv de estações fluviométricas a montante")
    ap.add_argument("--rain", nargs="*", help="nome=arquivo.csv[@utc] de chuva (mm por passo)")
    ap.add_argument("--horizons", nargs="+", type=int, default=[6, 12])
    ap.add_argument("--flood-threshold", type=float, default=19.0,
                    help="nível (m) de inundação p/ alvo binário; 19.0 = cota de inundação "
                         "do SGB em Estrela/Lajeado (confirme o datum da sua estação)")
    ap.add_argument("--train-end", default="2026-01-01")
    ap.add_argument("--val-end", default="2026-09-01")
    ap.add_argument("--out", default="dataset.csv")
    a = ap.parse_args()

    # 1) estação alvo
    h_raw = read_series(a.level)
    h = to_grid(h_raw)
    n_gaps = int(h.isna().sum())
    print(f"[nivel] {len(h_raw)} leituras -> grade 15min: {len(h)} passos, {n_gaps} vazios após interpolar lacunas <=1h")

    df = level_features(h)

    # 2) estações a montante (nível)
    for name, path, utc in parse_extra(a.upstream):
        up = to_grid(read_series(path, utc))
        f = level_features(up, prefix=f"up_{name}_", full=False)
        df = df.join(f, how="left")
        # diferença de nível em relação à estação alvo não é comparável (datums
        # diferentes), por isso só entram a variação e a taxa a montante.
        print(f"[montante] {name}: {up.notna().sum()} passos válidos")

    # 3) chuva
    # rain_cols = []
    # for name, path, utc in parse_extra(a.rain):
    #     r = read_series(path, utc)
    #     f = rain_features(r, name)
    #     df = df.join(f, how="left")
    #     rain_cols.append(name)
    #     print(f"[chuva] {name}: {r.notna().sum()} registros")
    # if len(rain_cols) > 1:  # média simples entre fontes (ideal: média areal ponderada)
    #     for w in (6, 24, 72):
    #         cols = [f"rain_{n}_sum_{w}h" for n in rain_cols]
    #         df[f"rain_mean_sum_{w}h"] = df[cols].mean(axis=1)

    # 4) sazonalidade
    doy = df.index.dayofyear
    hod = df.index.hour + df.index.minute / 60
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["hod_sin"], df["hod_cos"] = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)

    # 5) alvos
    df = add_targets(df, h, a.horizons, a.flood_threshold)

    # 6) limpeza e split
    n0 = len(df)
    df = df.dropna()
    print(f"[limpeza] {n0} -> {len(df)} linhas (removidas {n0 - len(df)} com janela/alvo incompleto)")
    df = add_split(df, a.train_end, a.val_end, purge_hours=max(a.horizons) + 24)

    df.index.name = "timestamp_gmt-3"
    df.to_csv(a.out, float_format="%.4f")
    print(f"\n[ok] {a.out}: {df.shape[0]} linhas x {df.shape[1]} colunas")

    # resumo por split
    thr = a.flood_threshold
    print("\nResumo por split (nível máx., horas acima do limiar):")
    for sp, g in df.groupby("split"):
        print(f"  {sp:5s} {g.index.min().date()} -> {g.index.max().date()} | "
              f"{len(g):6d} linhas | max={g['level'].max():.2f} m | "
              f">{thr} m: {(g['level'] >= thr).sum() / STEPS_PER_HOUR:.0f} h")


if __name__ == "__main__":
    main()