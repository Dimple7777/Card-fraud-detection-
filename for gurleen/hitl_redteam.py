"""
Milestone 4 - Human-in-the-loop red-teaming of the fraud detector.

Fraud analysts (i) confirm fraud from the alert queue and (ii) act as the fraudster: for each
confirmed case they write evasive variants (lower amount, daytime, in-person near home,
low-and-slow). Both enter the Experience-Replay fine-tune as KNOWN ANOMALIES through a hinge
term that pushes their reconstruction error above the operating threshold, while legitimate
replay data is reconstructed as usual. A second arm uses fraud invented from scratch (no real
case behind it) to show why the human input must be grounded in confirmed cases.
Confirmed cases come only from the training period (Jan 2019 - Mar 2020); test is Jun - Dec 2020.

Usage:  python hitl_redteam.py --data DIR_WITH_CSVs --out OUTPUT_DIR [--seeds 42,43,44]
"""

import argparse, os, time, json, random, copy, platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--out", default="outputs")
ap.add_argument("--seeds", default="42,43,44")
args = ap.parse_args()
OUT = args.out
for d in ("results", "figures", "models"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)
SEEDS = [int(s) for s in args.seeds.split(",")]

# ---------------- settings (same as notebooks 02/03 and Milestone 3/4) ----------------
SEED, BATCH_SIZE, FLAG_RATE, VAL_FRACTION = 42, 2048, 0.01, 0.20
CFG = {"hidden": (16,), "bottleneck": 8, "lr": 0.003, "weight_decay": 1e-5}
NOISE_SIGMA, MAX_EPOCHS, PATIENCE = 0.10, 25, 3
FT_LR, FT_EPOCHS = 3e-4, 10           # Section 1.3.2 fine-tuning settings
REPLAY_N = 200_000                     # legitimate replay sample used per fine-tune
RT_PER_PLAYBOOK = 500                  # analyst-authored fraud per playbook (training)
RT_EVAL_PER_PLAYBOOK = 1000            # fresh challenge set per playbook (evaluation)
RT_BATCH, LAMBDA, MARGIN_X = 128, 1.0, 2.0
torch.set_num_threads(os.cpu_count())
device = torch.device("cpu")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ---------------- data + exact preprocessing of notebook 03 ----------------
KEEP = ["trans_date_trans_time", "cc_num", "category", "amt", "gender", "lat", "long", "city_pop",
        "dob", "trans_num", "merch_lat", "merch_long", "is_fraud"]
t_load = time.time()
train_df = pd.read_csv(os.path.join(args.data, "fraudTrain.csv"), usecols=KEEP)
test_df = pd.read_csv(os.path.join(args.data, "fraudTest.csv"), usecols=KEEP)

def clean(df):
    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df = df.drop_duplicates(subset="trans_num").dropna()
    return df.sort_values("trans_date_trans_time").reset_index(drop=True)

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def build_features(df):
    ts = df["trans_date_trans_time"]
    out = pd.DataFrame(index=df.index)
    out["hour"] = ts.dt.hour
    out["day_of_week"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 3)).astype(int)
    out["age"] = (ts - df["dob"]).dt.days / 365.25
    out["gender_male"] = (df["gender"] == "M").astype(int)
    out["log_amt"] = np.log1p(df["amt"])
    out["log_city_pop"] = np.log1p(df["city_pop"])
    out["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    out["category"] = df["category"].values
    out["is_fraud"] = df["is_fraud"].values
    return out

def card_history_features(train_c, test_c):
    tr = train_c.assign(_split="train", _rid=np.arange(len(train_c)))
    te = test_c.assign(_split="test", _rid=np.arange(len(test_c)))
    full = (pd.concat([tr, te], ignore_index=True)
              .sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True))
    g = full.groupby("cc_num", sort=False)
    gap_hours = g["trans_date_trans_time"].diff().dt.total_seconds() / 3600
    n_prev = g.cumcount()
    past_mean = (g["amt"].cumsum() - full["amt"]) / n_prev.where(n_prev > 0)
    hist = pd.DataFrame({
        "log_hours_since_last": np.log1p(gap_hours.fillna(24.0)),
        "amt_vs_card_mean": (np.log1p(full["amt"]) - np.log1p(past_mean)).fillna(0.0),
        "has_history": (n_prev > 0).astype(int),
        "_split": full["_split"], "_rid": full["_rid"],
    })
    parts = []
    for name in ("train", "test"):
        h = hist[hist["_split"] == name].sort_values("_rid").drop(columns=["_split", "_rid"])
        parts.append(h.reset_index(drop=True))
    return parts

train_clean, test_clean = clean(train_df), clean(test_df)
del train_df, test_df
train_feat, test_feat = build_features(train_clean), build_features(test_clean)
train_hist, test_hist = card_history_features(train_clean, test_clean)
train_has_hist = train_hist.pop("has_history").to_numpy()
test_hist.pop("has_history")
train_feat = pd.concat([train_feat, train_hist], axis=1)
test_feat = pd.concat([test_feat, test_hist], axis=1)

split_idx = int(len(train_feat) * (1 - VAL_FRACTION))
tr_feat = train_feat.iloc[:split_idx].reset_index(drop=True)
va_feat = train_feat.iloc[split_idx:].reset_index(drop=True)
te_feat = test_feat.reset_index(drop=True)
tr_has_hist, va_has_hist = train_has_hist[:split_idx], train_has_hist[split_idx:]

tr_enc = pd.get_dummies(tr_feat, columns=["category"], prefix="cat", dtype=int)
SCALE_COLS = ["hour", "day_of_week", "month", "age", "log_amt", "log_city_pop", "distance_km",
              "log_hours_since_last", "amt_vs_card_mean"]
scaler = StandardScaler().fit(tr_enc[SCALE_COLS])
ENC_COLS = list(tr_enc.columns)
FEATURES = [c for c in ENC_COLS if c != "is_fraud"]
FI = {c: i for i, c in enumerate(FEATURES)}
CONT_IDX = [FI[c] for c in SCALE_COLS]
del tr_enc

def encode(feat_df):
    enc = pd.get_dummies(feat_df, columns=["category"], prefix="cat", dtype=int).reindex(
        columns=ENC_COLS, fill_value=0)
    enc[SCALE_COLS] = scaler.transform(enc[SCALE_COLS])
    return enc[FEATURES].to_numpy(np.float32), enc["is_fraud"].to_numpy(int)

X_tr, y_tr = encode(tr_feat)
X_va, y_va = encode(va_feat)
X_te, y_te = encode(te_feat)

# Input sanitization (Milestone 3, Section 2.1): clip scaled cols to train 0.05-99.95 pct
LO = np.percentile(X_tr[:, CONT_IDX], 0.05, axis=0).astype(np.float32)
HI = np.percentile(X_tr[:, CONT_IDX], 99.95, axis=0).astype(np.float32)
def sanitize(X):
    X = X.copy()
    X[:, CONT_IDX] = np.clip(X[:, CONT_IDX], LO, HI)
    return X
X_tr_s, X_va_s, X_te_s = sanitize(X_tr), sanitize(X_va), sanitize(X_te)
print(f"data ready in {time.time()-t_load:.1f}s | features {len(FEATURES)} | train {X_tr.shape} "
      f"val {X_va.shape} test {X_te.shape} | test fraud {y_te.sum()}", flush=True)

# ---------------- model ----------------
class AutoEncoder(nn.Module):
    def __init__(self, n_in, hidden=(16,), bottleneck=8):
        super().__init__()
        enc_dims = [n_in, *hidden, bottleneck]
        dec_dims = [bottleneck, *reversed(hidden), n_in]
        def mlp(dims):
            layers = []
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.encoder, self.decoder = mlp(enc_dims), mlp(dec_dims)
    def forward(self, x):
        return self.decoder(self.encoder(x))

@torch.no_grad()
def recon_error(model, X, bs=131072):
    model.eval()
    X = torch.from_numpy(X) if isinstance(X, np.ndarray) else X
    return torch.cat([((model(X[i:i+bs]) - X[i:i+bs]) ** 2).mean(1) for i in range(0, len(X), bs)]).numpy()

def ens_score(members, X):
    return np.mean([recon_error(m, X) for m in members], axis=0)

CONT_T = torch.tensor(CONT_IDX)
def add_noise(xb):
    noisy = xb.clone()
    noisy[:, CONT_T] += NOISE_SIGMA * torch.randn(len(xb), len(CONT_IDX))
    return noisy

def train_member(seed):
    """Denoising AE, early stopping on validation PR-AUC (Milestone 3, Section 4.4)."""
    set_seed(seed)
    m = AutoEncoder(len(FEATURES), CFG["hidden"], CFG["bottleneck"])
    opt = torch.optim.Adam(m.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    Xt = torch.from_numpy(X_tr_s); n = len(Xt)
    best, best_state, wait = -1, None, 0
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            xb = Xt[perm[i:i+BATCH_SIZE]]
            loss = ((m(add_noise(xb)) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pr = average_precision_score(y_va, recon_error(m, X_va_s))
        if pr > best + 1e-4:
            best, wait = pr, 0
            best_state = copy.deepcopy(m.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    m.load_state_dict(best_state)
    return m, {"seed": seed, "epochs": ep, "val_pr_auc": best, "train_time_s": time.time() - t0}

# ---------------- metrics ----------------
def metrics(y, s, thr):
    tb = np.quantile(s, 1 - FLAG_RATE)
    pb, pf = s >= tb, s >= thr
    return {"PR-AUC": average_precision_score(y, s),
            "Precision@1%": precision_score(y, pb, zero_division=0),
            "Recall@1%": recall_score(y, pb, zero_division=0),
            "F1@1%": f1_score(y, pb, zero_division=0),
            "Alert rate (fixed thr)": pf.mean(),
            "Recall (fixed thr)": recall_score(y, pf, zero_division=0)}

amt_te = test_clean["amt"].to_numpy()
cat_te = te_feat["category"].to_numpy()
HARD = {"fraud amt < $50": (y_te == 1) & (amt_te < 50),
        "fraud grocery_pos": (y_te == 1) & (cat_te == "grocery_pos"),
        "fraud night online (shopping_net, 22-03h)": (y_te == 1) & (cat_te == "shopping_net")
                                                     & te_feat["hour"].isin([22, 23, 0, 1, 2, 3]).to_numpy()}

def shift_S1(X):
    """Milestone 3 scenario S1 / Section 1.4 Interval 2: +1.0 sd log_amt, +0.5 sd distance."""
    X = X.copy(); X[:, FI["log_amt"]] += 1.0; X[:, FI["distance_km"]] += 0.5
    return X
X_te_S1 = sanitize(shift_S1(X_te))   # shift in scaled units, then the sanitizer clips

# ---------------- the analyst's attack playbooks ----------------
# Each playbook is written the way a fraud analyst would describe an attack. It takes a real
# cardholder's legitimate transaction (the "victim": age, gender, city, card history, date) and
# rewrites only what the fraudster controls: merchant category, amount, time, pace, location.
CATS = sorted(train_feat["category"].unique())
DIST_P95, DIST_P999 = np.percentile(tr_feat["distance_km"], [95, 99.9])

def playbook(name, v, rng):
    n = len(v)
    log_past_mean = v["log_amt"].to_numpy() - v["amt_vs_card_mean"].to_numpy()
    past_mean = np.expm1(log_past_mean)
    if name == "card_testing":            # many tiny online charges, minutes apart, often at night
        cat = rng.choice(["misc_net", "shopping_net"], n)
        amt = rng.uniform(1, 10, n)
        hour = np.where(rng.random(n) < 0.6, rng.choice([22, 23, 0, 1, 2, 3], n), rng.integers(0, 24, n))
        gap_h = rng.uniform(1, 10, n) / 60
        dist = v["distance_km"].to_numpy()
    elif name == "night_spree":          # account takeover: large online purchases late at night, rapid
        cat = rng.choice(["shopping_net", "misc_net", "shopping_pos"], n, p=[.5, .3, .2])
        amt = rng.uniform(300, 1200, n)
        hour = rng.choice([22, 23, 0, 1, 2, 3], n)
        gap_h = rng.uniform(0.05, 1.0, n)
        dist = v["distance_km"].to_numpy()
    elif name == "cash_out_far":         # stolen card used in person far from home, mid-size amounts
        cat = rng.choice(["misc_pos", "personal_care", "travel", "entertainment"], n)
        amt = rng.uniform(80, 400, n)
        hour = rng.integers(10, 21, n)
        gap_h = rng.uniform(0.5, 6, n)
        dist = rng.uniform(DIST_P95, DIST_P999, n)
    elif name == "mimicry":              # careful fraudster copies the cardholder: usual amount, near home, daytime
        cat = rng.choice(["grocery_pos", "gas_transport", "health_fitness", "food_dining"], n)
        amt = np.clip(past_mean * rng.uniform(0.7, 1.3, n), 1, None)
        hour = rng.integers(9, 19, n)
        gap_h = np.expm1(v["log_hours_since_last"].to_numpy())
        dist = v["distance_km"].to_numpy() * rng.uniform(0.5, 1.0, n)
    else:
        raise ValueError(name)
    out = pd.DataFrame({
        "hour": hour, "day_of_week": v["day_of_week"].to_numpy(), "month": v["month"].to_numpy(),
        "age": v["age"].to_numpy(), "gender_male": v["gender_male"].to_numpy(),
        "log_amt": np.log1p(amt), "log_city_pop": v["log_city_pop"].to_numpy(),
        "distance_km": dist, "category": cat, "is_fraud": 1,
        "log_hours_since_last": np.log1p(gap_h),
    })
    out["amt_vs_card_mean"] = out["log_amt"] - log_past_mean
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 3)).astype(int)
    return out

PLAYBOOKS = ["card_testing", "night_spree", "cash_out_far", "mimicry"]
tr_victims = tr_feat[(tr_feat.is_fraud == 0) & (tr_has_hist == 1)].reset_index(drop=True)
va_victims = va_feat[(va_feat.is_fraud == 0) & (va_has_hist == 1)].reset_index(drop=True)

def make_redteam(victims, per_pb, rng, books=PLAYBOOKS):
    Xs, tags = [], []
    for pb in books:
        v = victims.iloc[rng.choice(len(victims), per_pb, replace=False)]
        X, _ = encode(playbook(pb, v, rng))
        Xs.append(sanitize(X)); tags += [pb] * per_pb
    return np.vstack(Xs), np.array(tags)

# fresh challenge set: victims from the VALIDATION period, never used for training
RT_EVAL_X, RT_EVAL_TAG = make_redteam(va_victims, RT_EVAL_PER_PLAYBOOK, np.random.default_rng(999))



def variant(name, f, rng):
    """Analyst-authored evasive variant of a confirmed fraud case (feature-frame edit)."""
    f = f.copy().reset_index(drop=True); n = len(f)
    log_pm = f["log_amt"] - f["amt_vs_card_mean"]
    if name in ("lower_amount", "low_and_slow"):
        f["log_amt"] = np.log1p(np.clip(np.expm1(log_pm) * rng.uniform(0.8, 1.5, n), 1, None))
    if name in ("daytime", "low_and_slow"):
        f["hour"] = rng.integers(9, 19, n)
    if name == "in_person_near_home":
        f["category"] = rng.choice(["grocery_pos", "gas_transport"], n)
        f["distance_km"] = f["distance_km"] * rng.uniform(0.3, 0.7, n)
    f["amt_vs_card_mean"] = f["log_amt"] - log_pm
    f["is_night"] = ((f["hour"] >= 22) | (f["hour"] <= 3)).astype(int)
    f["is_fraud"] = 1
    return f

VARIANTS = ["lower_amount", "daytime", "in_person_near_home", "low_and_slow"]
tr_fraud = tr_feat[(tr_feat.is_fraud == 1) & (tr_has_hist == 1)].reset_index(drop=True)
te_has = np.ones(len(te_feat), bool)  # test cards all have history from train period mostly
te_fraud = te_feat[te_feat.is_fraud == 1].reset_index(drop=True)

# test-time evasion challenge: evasive variants of REAL TEST fraud (never trained on)
rng_e = np.random.default_rng(7)
EV_X, EV_TAG = [], []
for v in VARIANTS:
    X, _ = encode(variant(v, te_fraud, rng_e)); EV_X.append(sanitize(X)); EV_TAG += [v] * len(te_fraud)
EV_X = np.vstack(EV_X); EV_TAG = np.array(EV_TAG)

def fine_tune(base, thr_m, replay_X, known_X, seed, lam, mx):
    set_seed(seed)
    m = copy.deepcopy(base)
    opt = torch.optim.Adam(m.parameters(), lr=FT_LR, weight_decay=CFG["weight_decay"])
    Xr = torch.from_numpy(replay_X); n = len(Xr)
    Xk = torch.from_numpy(known_X) if known_X is not None else None
    t0 = time.time()
    for ep in range(FT_EPOCHS):
        m.train(); perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            xb = Xr[perm[i:i+BATCH_SIZE]]
            loss = ((m(add_noise(xb)) - xb) ** 2).mean()
            if Xk is not None:
                fb = Xk[torch.randint(0, len(Xk), (RT_BATCH,))]
                loss = loss + lam * torch.relu(mx * thr_m - ((m(fb) - fb) ** 2).mean(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m, time.time() - t0


# ---------------- evaluation ----------------
def evaluate_model(arm, seed, members, extra=None):
    thr = float(np.quantile(ens_score(members, X_va_s), 1 - FLAG_RATE))
    s = ens_score(members, X_te_s); tb = np.quantile(s, 1 - FLAG_RATE)
    r = {"arm": arm, "seed": seed, **metrics(y_te, s, thr)}
    for h, mk in HARD.items():
        r[f"Recall@1% | {h}"] = (s[mk] >= tb).mean()
    se = ens_score(members, EV_X)
    for v in VARIANTS:
        r[f"Evasion detect | {v}"] = (se[EV_TAG == v] >= thr).mean()
    r["Evasion detect | all"] = (se >= thr).mean()
    s1 = ens_score(members, X_te_S1)
    m1 = metrics(y_te, s1, thr)
    r["S1 PR-AUC"], r["S1 Recall@1%"], r["S1 alert rate (fixed thr)"] = m1["PR-AUC"], m1["Recall@1%"], m1["Alert rate (fixed thr)"]
    r["threshold_val_p99"] = thr
    if extra: r.update(extra)
    return r

proc_mem = lambda: __import__("psutil").Process().memory_info().rss / 1e6
ROWS, LOPO, ENS_INFO = [], [], []
t0 = time.time(); base = []
for s in (42, 43, 44):
    m, info = train_member(s); base.append(m); ENS_INFO.append(info)
base_train_time = time.time() - t0
thr_m = [float(np.quantile(recon_error(m, X_va_s), 1 - FLAG_RATE)) for m in base]
ROWS.append(evaluate_model("0 Deployed DAE ensemble (no update)", 0, base))
print(ROWS[-1], flush=True)
legit_idx = np.where(y_tr == 0)[0]
LAM, MX = 1.0, 1.0

def run_arm(arm, seed, known, extra=None):
    mem, t = [], 0.0
    for k, b in enumerate(base):
        mm, tt = fine_tune(b, thr_m[k], replay_X, known, seed * 10 + k, LAM, MX); mem.append(mm); t += tt
    ROWS.append(evaluate_model(arm, seed, mem, {"update_time_s": t, "n_known_anomalies": 0 if known is None else len(known), **(extra or {})}))
    print({k: ROWS[-1][k] for k in ("arm", "seed", "PR-AUC", "Recall@1%", "Evasion detect | all", "S1 PR-AUC")}, flush=True)
    return mem

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    replay_X = X_tr_s[rng.choice(legit_idx, REPLAY_N, replace=False)]
    syn_X, _ = make_redteam(tr_victims, RT_PER_PLAYBOOK, rng)
    conf_all = tr_fraud.iloc[rng.choice(len(tr_fraud), 500, replace=False)].reset_index(drop=True)
    run_arm("1 Replay only", seed, None)
    run_arm("2 Replay + invented fraud (no real cases)", seed, syn_X)
    Xc500 = sanitize(encode(conf_all)[0])
    run_arm("3 Replay + 500 confirmed fraud", seed, Xc500)
    for K in (50, 200, 500):
        conf = conf_all.iloc[:K]
        Xc = sanitize(encode(conf)[0])
        var = {v: sanitize(encode(variant(v, conf, rng))[0]) for v in VARIANTS}
        known = np.vstack([Xc] + list(var.values()))
        mem = run_arm(f"4 Replay + {K} confirmed + analyst variants", seed, known,
                      {"process_mem_MB": proc_mem()})
        if K == 500 and seed == SEEDS[0]:
            best_mem = mem
            for k, mm in enumerate(mem):
                torch.save(mm.state_dict(), os.path.join(OUT, "models", f"dae_hitl_v4_member{k}.pt"))
        if K == 500:   # leave-one-variant-out
            for held in VARIANTS:
                kn = np.vstack([Xc] + [var[v] for v in VARIANTS if v != held])
                mem_l = [fine_tune(b, thr_m[k], replay_X, kn, seed * 10 + k, LAM, MX)[0] for k, b in enumerate(base)]
                thr = float(np.quantile(ens_score(mem_l, X_va_s), 1 - FLAG_RATE))
                se = ens_score(mem_l, EV_X[EV_TAG == held])
                LOPO.append({"seed": seed, "held_out_variant": held,
                             "held-out evasion detect": (se >= thr).mean(),
                             "test PR-AUC": average_precision_score(y_te, ens_score(mem_l, X_te_s))})
    pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "results", "hitl_redteam_raw_runs.csv"), index=False)

def lat_ms(members, n=3000):
    x = torch.from_numpy(X_te_s[:1]); ts = []
    for _ in range(n):
        t = time.perf_counter()
        with torch.no_grad():
            _ = np.mean([((mm(x) - x) ** 2).mean().item() for mm in members])
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 90))
t = time.perf_counter(); _ = ens_score(best_mem, X_te_s); batch_s = time.perf_counter() - t
lb, lh = lat_ms(base), lat_ms(best_mem)
EFF = {"base_ensemble_train_time_s": base_train_time, "base_members": ENS_INFO,
       "latency_ms_base_p50_p90": lb, "latency_ms_hitl_p50_p90": lh,
       "batch_throughput_txn_per_s": len(X_te_s) / batch_s,
       "params_ensemble": sum(p.numel() for m in base for p in m.parameters()),
       "model_file_KB_total": sum(os.path.getsize(os.path.join(OUT, "models", f"dae_hitl_v4_member{k}.pt")) for k in range(3)) / 1024,
       "known_anomaly_set_KB_K500": (500 * 5 * len(FEATURES) * 4) / 1024,
       "process_mem_MB": proc_mem(), "python": platform.python_version(), "torch": torch.__version__,
       "cpu_cores": os.cpu_count(), "lambda": LAM, "margin_x_threshold": MX, "ft_lr": FT_LR, "ft_epochs": FT_EPOCHS,
       "replay_n": REPLAY_N}
raw = pd.DataFrame(ROWS); lopo = pd.DataFrame(LOPO)
raw.to_csv(os.path.join(OUT, "results", "hitl_redteam_raw_runs.csv"), index=False)
lopo.to_csv(os.path.join(OUT, "results", "hitl_redteam_lovo.csv"), index=False)
json.dump(EFF, open(os.path.join(OUT, "results", "hitl_redteam_efficiency.json"), "w"), indent=2)
num = [c for c in raw.select_dtypes("number").columns if c != "seed"]
raw.groupby("arm", sort=False)[num].agg(["mean", "std"]).to_csv(os.path.join(OUT, "results", "hitl_redteam_summary.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(raw.groupby("arm", sort=False)[num].mean().T.round(4).to_string())
print(raw.groupby("arm", sort=False)[["PR-AUC", "Recall@1%", "S1 PR-AUC", "Evasion detect | all"]].std().round(4))
print(lopo.groupby("held_out_variant")[["held-out evasion detect", "test PR-AUC"]].agg(["mean", "std"]).round(4))
print(json.dumps(EFF, indent=2, default=str))

# ---------------- Gaussian-noise robustness before / after the update (Table 3.4.2) ----------------
NOISE_ROWS = []
for name, mem in [("deployed", base), ("after CL+HITL (seed %d)" % SEEDS[0], best_mem)]:
    thr = float(np.quantile(ens_score(mem, X_va_s), 1 - FLAG_RATE))
    for sig in (0.0, 0.1, 0.3):
        prs, rcs = [], []
        for s in ((42,) if sig == 0 else (42, 43, 44)):
            rng = np.random.default_rng(s); X = X_te.copy()
            X[:, CONT_IDX] += rng.normal(0, sig, (len(X), len(CONT_IDX))).astype(np.float32)
            m_ = metrics(y_te, ens_score(mem, sanitize(X)), thr)
            prs.append(m_["PR-AUC"]); rcs.append(m_["Recall@1%"])
        NOISE_ROWS.append({"model": name, "sigma": sig, "PR-AUC": np.mean(prs), "Recall@1%": np.mean(rcs)})
pd.DataFrame(NOISE_ROWS).to_csv(os.path.join(OUT, "results", "hitl_redteam_noise.csv"), index=False)
print(pd.DataFrame(NOISE_ROWS).round(4))
