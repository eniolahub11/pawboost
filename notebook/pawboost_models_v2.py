# %% [markdown]
# # PawBoost models v2: adoption wait, photo appeal, bot guard
# Trains the small models behind PawBoost, the fundraising app for PetFinder.my's "AI Fur Good" hackathon.
# Everything is chosen to run in the visitor's browser at no server cost:
#
# * **Photo appeal:** a small pretrained image encoder (ONNX, run in the browser with onnxruntime-web) turns a photo
#   into an embedding; a ridge head trained on Pawpularity scores it. Three encoders are compared on accuracy and download size.
# * **Adoption wait:** an ordinal logistic model on listing facts, description words, breed/state/colour, the photo
#   appeal score and an image probe, exported as one small JSON file. Compared with v1 (no image) and with LightGBM.
# * **Bot guard:** a logistic model on page-session signals (simulated, and labelled as such).
#
# Validation for adoption is grouped by rescuer (5-fold GroupKFold), because one rescuer's listings look alike.
# Feature code mirrors `app/js/models.js`; the last cells check that the exported JSON reproduces the predictions.

# %%
import os, re, json, glob, math, random, time, subprocess, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.metrics import cohen_kappa_score, mean_squared_error, roc_auc_score, roc_curve
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from PIL import Image

SEED = 42
np.random.seed(SEED); random.seed(SEED)
INPUT = os.environ.get("PAW_INPUT", "/kaggle/input")
OUT = os.environ.get("PAW_OUT", "/kaggle/working/models"); os.makedirs(OUT, exist_ok=True)
QUICK = int(os.environ.get("PAW_QUICK", "0"))  # >0 = use only this many images (for testing)

def find(pattern):
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    print(pattern, "->", hits[:5])
    return hits

def g5(x):  # 5 significant digits keeps the JSON small
    return float(f"{float(x):.5g}")

try:
    import onnxruntime as ort
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    import onnxruntime as ort
print("onnxruntime", ort.__version__)

# %% [markdown]
# ## 1. Data
# The competition provides the PetFinder.my Adoption Prediction data (listings with adoption speed and photos) and the
# Pawpularity data (photos with a popularity score). No live PetFinder.my data is used.

# %%
adopt_csv = [p for p in find("train.csv") if "pawpular" not in p.lower() and os.path.getsize(p) > 1_000_000]
paw_csv = [p for p in find("train.csv") if "pawpular" in p.lower()]
if not adopt_csv:
    adopt_csv = [p for p in find("train.csv") if "AdoptionSpeed" in open(p, encoding="utf8", errors="ignore").readline()]
if not paw_csv:
    paw_csv = [p for p in find("train.csv") if "Pawpularity" in open(p, encoding="utf8", errors="ignore").readline()]
A = pd.read_csv(adopt_csv[0])
P = pd.read_csv(paw_csv[0])
A["Description"] = A.Description.fillna("").astype(str)
adopt_dir = os.path.dirname(os.path.dirname(adopt_csv[0])) if os.path.basename(os.path.dirname(adopt_csv[0])) == "train" else os.path.dirname(adopt_csv[0])
labels = {}
for name in ("BreedLabels", "StateLabels", "ColorLabels"):
    hit = [p for p in find(f"{name}.csv")]
    labels[name] = pd.read_csv(hit[0]) if hit else None
print(A.shape, P.shape, adopt_dir)
print(A.AdoptionSpeed.value_counts().sort_index())

# %% [markdown]
# ## 2. Image encoder: pick the one that predicts photo appeal best for its download size
# Each candidate is an ONNX export on the Hugging Face hub that the browser downloads once and caches. Preprocessing
# follows each model's own `preprocessor_config.json` and is written out to the JSON so the browser repeats it.

# %%
from huggingface_hub import list_repo_files, hf_hub_download
CANDIDATES = ["Xenova/mobileclip_s0", "Xenova/dinov2-small", "Xenova/clip-vit-base-patch32"]
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count() or 4

def _size(v):
    if isinstance(v, (int, float)): return int(v)
    if isinstance(v, dict): return int(v.get("shortest_edge") or v.get("height") or v.get("width"))
    return None

def load_encoder(repo):
    files = list_repo_files(repo)
    prefs = ["onnx/vision_model_quantized.onnx", "onnx/model_quantized.onnx", "onnx/vision_model_int8.onnx",
             "onnx/vision_model.onnx", "onnx/model.onnx"]
    f = next((p for p in prefs if p in files), None)
    if f is None: raise RuntimeError(f"no vision onnx in {repo}: {[x for x in files if x.endswith('.onnx')]}")
    path = hf_hub_download(repo, f)
    cfg = json.load(open(hf_hub_download(repo, "preprocessor_config.json")))
    sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    if len(ins) != 1: raise RuntimeError(f"{repo}/{f} needs {len(ins)} inputs")
    outs = [o.name for o in sess.get_outputs()]
    out = "image_embeds" if "image_embeds" in outs else ("pooler_output" if "pooler_output" in outs else outs[0])
    crop = cfg.get("crop_size") if cfg.get("do_center_crop", True) else None
    pre = {"resize_shortest": _size(cfg.get("size", 224)), "crop": _size(crop) if crop else None,
           "rescale": float(cfg.get("rescale_factor", 1 / 255)) if cfg.get("do_rescale", True) else 1.0,
           "mean": [float(x) for x in cfg.get("image_mean", [0, 0, 0])] if cfg.get("do_normalize", True) else [0, 0, 0],
           "std": [float(x) for x in cfg.get("image_std", [1, 1, 1])] if cfg.get("do_normalize", True) else [1, 1, 1]}
    if pre["crop"] is None: pre["crop"] = pre["resize_shortest"]
    return {"repo": repo, "file": f, "size_mb": os.path.getsize(path) / 1e6, "sess": sess, "input": ins[0].name,
            "output": out, "pre": pre}

def preprocess(im, pre, resample=Image.BICUBIC):
    im = im.convert("RGB")
    w, h = im.size; s = pre["resize_shortest"] / min(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), resample)
    c = pre["crop"]; left, top = (nw - c) // 2, (nh - c) // 2
    im = im.crop((left, top, left + c, top + c))
    a = np.asarray(im, dtype=np.float32) * pre["rescale"]
    a = (a - np.array(pre["mean"], np.float32)) / np.array(pre["std"], np.float32)
    return a.transpose(2, 0, 1)

def embed(enc, paths, resample=Image.BICUBIC, bs=16):
    vecs, batch, t0 = [], [], time.time()
    def run(b):
        try:
            o = enc["sess"].run([enc["output"]], {enc["input"]: np.stack(b)})[0]
        except Exception:
            o = np.concatenate([enc["sess"].run([enc["output"]], {enc["input"]: x[None]})[0] for x in b])
        if o.ndim == 3: o = o[:, 0]
        return o
    for i, p in enumerate(paths):
        batch.append(preprocess(Image.open(p), enc["pre"], resample))
        if len(batch) == bs: vecs.append(run(batch)); batch = []
        if i and i % 2000 == 0: print(f"  {i}/{len(paths)} {time.time() - t0:.0f}s")
    if batch: vecs.append(run(batch))
    E = np.concatenate(vecs).astype(np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-9)

paw_dir = os.path.dirname(paw_csv[0])
def paw_path(i):
    for sub in ("train", "train_images", ""):
        p = os.path.join(paw_dir, sub, f"{i}.jpg")
        if os.path.exists(p): return p
if QUICK: P = P.sample(QUICK, random_state=SEED).reset_index(drop=True)
paw_paths = [paw_path(i) for i in P.Id]
yP = P.Pawpularity.values.astype(float)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
kf = KFold(5, shuffle=True, random_state=SEED)
ALPHAS = np.logspace(-1, 3, 9)

def photo_cv(E):
    oof = np.zeros(len(E))
    for tr, va in kf.split(E):
        oof[va] = RidgeCV(alphas=ALPHAS).fit(E[tr], yP[tr]).predict(E[va])
    idx = np.random.default_rng(SEED).integers(0, len(E), (20000, 2))
    gap = np.abs(yP[idx[:, 0]] - yP[idx[:, 1]]) >= 20
    agree = np.sign(oof[idx[:, 0]] - oof[idx[:, 1]]) == np.sign(yP[idx[:, 0]] - yP[idx[:, 1]])
    return oof, {"rmse": rmse(yP, oof), "rmse_baseline": rmse(yP, np.full(len(yP), yP.mean())),
                 "spearman": float(pd.Series(oof).corr(pd.Series(yP), method="spearman")),
                 "pair_accuracy_gap20": float(agree[gap].mean())}

results, encs, embs = [], {}, {}
for repo in CANDIDATES:
    try:
        t0 = time.time(); enc = load_encoder(repo)
        E = embed(enc, paw_paths)
        _, r = photo_cv(E)
        r.update(repo=repo, file=enc["file"], size_mb=round(enc["size_mb"], 1), dim=E.shape[1], secs=round(time.time() - t0))
        results.append(r); encs[repo] = enc; embs[repo] = E
        print(r)
    except Exception as e:
        print("skip", repo, "->", repr(e)[:300])
res_df = pd.DataFrame(results).set_index("repo")
print(res_df[["file", "size_mb", "dim", "rmse", "rmse_baseline", "spearman", "pair_accuracy_gap20", "secs"]].round(3))

# %% [markdown]
# Choice rule: lowest cross-validated RMSE among encoders of at most 60 MB (a one-time, cached download on a phone).
# The 12 human-labelled photo flags in the Pawpularity data are shown as a reference point.

# %%
FLAGS = [c for c in P.columns if c not in ("Id", "Pawpularity")]
oof_flags = np.zeros(len(P))
for tr, va in kf.split(P):
    oof_flags[va] = Ridge(alpha=10).fit(P[FLAGS].iloc[tr], yP[tr]).predict(P[FLAGS].iloc[va])
print("12 human flags RMSE:", round(rmse(yP, oof_flags), 3))
ok = res_df[res_df.size_mb <= 60]
CHOSEN = (ok if len(ok) else res_df).rmse.idxmin()
enc = encs[CHOSEN]; EP = embs[CHOSEN]
oofP, res_photo = photo_cv(EP)
res_photo["rmse_human_flags"] = rmse(yP, oof_flags)
print("chosen:", CHOSEN, json.dumps({k: round(v, 4) for k, v in res_photo.items()}))

# error analysis: where is the photo model wrong?
err = pd.DataFrame({"abs_err": np.abs(oofP - yP), "true_band": pd.cut(yP, [0, 20, 40, 60, 80, 100])})
print(err.groupby("true_band", observed=True).abs_err.agg(["mean", "count"]).round(1))
print("flag effects on error:", {f: round(float(err.abs_err[P[f] == 1].mean() - err.abs_err[P[f] == 0].mean()), 2) for f in FLAGS})

# %% [markdown]
# ### Browser drift check
# The browser resizes photos with canvas smoothing, not PIL's bicubic filter. Re-embedding 300 photos with a different
# resize filter shows how much the score can move because of that.

# %%
head = RidgeCV(alphas=ALPHAS).fit(EP, yP)
sub = list(range(min(300, len(paw_paths))))
E_bl = embed(enc, [paw_paths[i] for i in sub], resample=Image.BILINEAR)
s_ref, s_bl = head.predict(EP[sub]), head.predict(E_bl)
res_photo["drift_mean_abs"] = float(np.abs(s_ref - s_bl).mean())
res_photo["drift_corr"] = float(np.corrcoef(s_ref, s_bl)[0, 1])
print(f"score change with bilinear resize: mean |diff| {res_photo['drift_mean_abs']:.2f} points, corr {res_photo['drift_corr']:.3f}")

exp_p = {"kind": "embed_ridge", "trained": True, "encoder": {"repo": CHOSEN, "file": enc["file"], "output": enc["output"],
         "size_mb": round(enc["size_mb"], 1), "pre": enc["pre"]},
         "coef": [g5(x) for x in head.coef_], "intercept": g5(head.intercept_), "alpha": float(head.alpha_),
         "metrics": {k: round(v, 4) for k, v in res_photo.items()},
         "candidates": res_df[["size_mb", "rmse", "pair_accuracy_gap20"]].round(3).reset_index().to_dict("records")}
json.dump(exp_p, open(f"{OUT}/photo.json", "w"), separators=(",", ":"))
print("photo.json", os.path.getsize(f"{OUT}/photo.json"), "bytes")

# %% [markdown]
# ## 3. Adoption-wait model
# Target: AdoptionSpeed (0 same day … 4 not adopted after 100 days). Features: what a rescuer controls or knows when
# writing a listing, words in the description, breed/state/colour, how many listings the rescuer has posted, and two
# scores from the listing's first photo (photo appeal, and an image probe trained on adoption speed).

# %%
img_dirs = [d for d in glob.glob(f"{INPUT}/**/train_images", recursive=True) if "pawpular" not in d.lower()]
print("adoption image dirs:", img_dirs[:3])
def adopt_path(pid):
    for d in img_dirs:
        p = os.path.join(d, f"{pid}-1.jpg")
        if os.path.exists(p): return p
if QUICK: A = A.sample(min(len(A), QUICK * 2), random_state=SEED).reset_index(drop=True)
a_paths = [adopt_path(pid) for pid in A.PetID]
has_img = np.array([p is not None for p in a_paths])
print("listings with a first photo:", has_img.mean().round(3))
t0 = time.time()
EA = np.zeros((len(A), EP.shape[1]), np.float32)
EA[has_img] = embed(enc, [p for p in a_paths if p])
print(f"embedded {has_img.sum()} adoption photos in {time.time() - t0:.0f}s")
appeal = np.where(has_img, head.predict(EA), np.nan)
print("photo appeal on adoption photos: mean", np.nanmean(appeal).round(1), "sd", np.nanstd(appeal).round(1))

# %%
def tokenize(text):
    return re.sub(r"[^a-z0-9\s]", " ", str(text if isinstance(text, str) else "").lower()).split()

def adoption_features(df):
    words = df.Description.apply(tokenize)
    n = words.apply(len)
    age = df.Age.clip(lower=0)
    fee = df.Fee.clip(lower=0)
    photos = df.PhotoAmt.clip(lower=0)
    qty = df.Quantity.clip(lower=1)
    mixed = (df.Breed1 == 307) | ((df.Breed2 != 0) & (df.Breed2 != df.Breed1))
    return pd.DataFrame({
        "is_cat": (df.Type == 2).astype(float),
        "log_age": np.log1p(age),
        "age_le3": (age <= 3).astype(float),
        "breed_mixed": mixed.astype(float),
        "gender_male": (df.Gender == 1).astype(float),
        "gender_group": (df.Gender == 3).astype(float),
        "size": df.MaturitySize.astype(float),
        "fur": df.FurLength.astype(float),
        "vacc_yes": (df.Vaccinated == 1).astype(float),
        "vacc_unknown": (df.Vaccinated == 3).astype(float),
        "dew_yes": (df.Dewormed == 1).astype(float),
        "dew_unknown": (df.Dewormed == 3).astype(float),
        "ster_yes": (df.Sterilized == 1).astype(float),
        "ster_unknown": (df.Sterilized == 3).astype(float),
        "health_minor": (df.Health == 2).astype(float),
        "health_serious": (df.Health == 3).astype(float),
        "log_qty": np.log(qty),
        "fee_free": (fee == 0).astype(float),
        "log_fee": np.log1p(fee),
        "log_photos": np.log1p(photos),
        "no_photo": (photos == 0).astype(float),
        "has_video": (df.VideoAmt > 0).astype(float),
        "log_desc_words": np.log1p(n),
        "desc_empty": (n == 0).astype(float),
    })

groups = A.RescuerID.values
yA = A.AdoptionSpeed.values.astype(int)
rescuer_n = A.groupby("RescuerID").PetID.transform("count").values
APPEAL_DEFAULT = float(np.nanmean(appeal))

def extra_features(img_adopt):
    return pd.DataFrame({"log_rescuer_listings": np.log1p(rescuer_n),
                         "photo_appeal": np.where(has_img, appeal, APPEAL_DEFAULT) / 100,
                         "img_adopt": img_adopt})

def cat_tokens(df):
    out = []
    for b1, b2, st, c1, c2 in zip(df.Breed1, df.Breed2, df.State, df.Color1, df.Color2):
        t = [f"breed:{b1}", f"state:{st}", f"color:{c1}"]
        if b2 not in (0, b1): t.append(f"breed2:{b2}")
        if c2: t.append(f"color:{c2}")
        out.append(t)
    return out

XB = adoption_features(A)
FEATS_V1 = list(XB.columns)
CATS = cat_tokens(A)

class Ordinal:
    """All-threshold ordinal logistic regression: P(y<=k) = sigmoid(t_k - s), s = Xw + Vv + Cc.
    V = description words (binary), C = breed/state/colour tokens. L2 on w, v, c. L-BFGS with analytic gradient."""
    def __init__(self, l2=1.0, l2_vocab=4.0, l2_cat=4.0, min_df=40, max_vocab=400, min_cat=30, use_cats=True):
        self.l2, self.l2v, self.l2c, self.min_df, self.max_vocab, self.min_cat, self.use_cats = \
            l2, l2_vocab, l2_cat, min_df, max_vocab, min_cat, use_cats
    def _sparse(self, texts, cats, fit=False):
        import scipy.sparse as sp
        if fit:
            self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, binary=True, min_df=self.min_df,
                                      max_features=self.max_vocab, token_pattern=None)
            self.cc = CountVectorizer(analyzer=lambda t: t, binary=True, min_df=self.min_cat)
            V = self.cv.fit_transform(texts)
            C = self.cc.fit_transform(cats) if self.use_cats else sp.csr_matrix((len(texts), 0))
        else:
            V = self.cv.transform(texts)
            C = self.cc.transform(cats) if self.use_cats else sp.csr_matrix((len(texts), 0))
        return sp.hstack([V, C]).tocsr().astype(np.float64), V.shape[1]
    def fit(self, X, texts, cats, y):
        from scipy.optimize import minimize
        from scipy.special import expit
        self.features = list(X.columns)
        self.mean = X.mean().values; self.std = X.std().replace(0, 1).values
        Z = (X.values - self.mean) / self.std
        V, nv = self._sparse(texts, cats, fit=True)
        y = np.asarray(y, int); n, p, m = len(y), Z.shape[1], V.shape[1]
        pen = np.r_[np.full(nv, self.l2v), np.full(m - nv, self.l2c)]
        def unpack(theta):
            w, v = theta[:p], theta[p:p + m]; t0, d = theta[p + m], theta[p + m + 1:]
            return w, v, np.r_[t0, t0 + np.cumsum(np.exp(d))], d
        def f(theta):
            w, v, t, d = unpack(theta)
            s = Z @ w + V @ v
            tp = np.r_[-np.inf, t, np.inf]
            Fa, Fb = expit(tp[y + 1] - s), expit(tp[y] - s)
            pr = np.clip(Fa - Fb, 1e-12, None)
            fa, fb = Fa * (1 - Fa), Fb * (1 - Fb)
            loss = -np.log(pr).mean() + (self.l2 * w @ w + (pen * v) @ v) / n
            gs = (fa - fb) / pr / n
            gw = Z.T @ gs + 2 * self.l2 * w / n
            gv = V.T @ gs + 2 * pen * v / n
            gt = np.zeros(4); up, lo = y, y - 1
            np.add.at(gt, up[up <= 3], -(fa / pr / n)[up <= 3])
            np.add.at(gt, lo[lo >= 0], (fb / pr / n)[lo >= 0])
            gd = np.array([gt[j + 1:].sum() * np.exp(d[j]) for j in range(3)])
            return loss, np.r_[gw, gv, gt.sum(), gd]
        r = minimize(f, np.r_[np.zeros(p + m), -2.0, np.zeros(3)], jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        self.w, v, self.t, _ = unpack(r.x)
        self.v, self.c = v[:nv], v[nv:]
        self.vocab = self.cv.get_feature_names_out()
        self.cat_names = self.cc.get_feature_names_out() if self.use_cats else []
        return self
    def score(self, X, texts, cats):
        V, _ = self._sparse(texts, cats)
        return ((X[self.features].values - self.mean) / self.std) @ self.w + V @ np.r_[self.v, self.c]
    def proba(self, X, texts, cats):
        s = self.score(X, texts, cats)
        cum = 1 / (1 + np.exp(-(self.t[None, :] - s[:, None])))
        return np.clip(np.diff(np.hstack([np.zeros((len(s), 1)), cum, np.ones((len(s), 1))]), axis=1), 0, 1)

def qwk(y, p): return cohen_kappa_score(y, p, weights="quadratic")
def fit_cutoffs(score, y):
    qs = np.cumsum(np.bincount(y, minlength=5))[:-1] / len(y)
    return np.quantile(score, qs)

def img_probe(tr, va):
    """Ridge probe from the photo embedding to adoption speed. Training rows get out-of-fold probe values
    (inner GroupKFold), validation rows get the probe fit on all training rows: no label leaks into a feature."""
    f_tr = np.zeros(len(tr))
    for itr, iva in GroupKFold(5).split(tr, groups=groups[tr]):
        a, b = tr[itr], tr[iva]
        f_tr[iva] = Ridge(alpha=10).fit(EA[a], yA[a]).predict(EA[b])
    r = Ridge(alpha=10).fit(EA[tr], yA[tr])
    return f_tr, r.predict(EA[va]), r

gkf = GroupKFold(n_splits=5)
VARIANTS = {"v1: listing facts + words": dict(extra=False, cats=False),
            "+ breed/state/colour + rescuer listings": dict(extra="no_img", cats=True),
            "v2: + photo appeal + image probe": dict(extra=True, cats=True)}
oof = {k: np.zeros((len(A), 5)) for k in VARIANTS}
cut = {k: np.zeros(len(A), int) for k in VARIANTS}
oof_lgb = np.zeros(len(A)); cut_lgb = np.zeros(len(A), int)
import lightgbm as lgb
texts = A.Description
for fold, (tr, va) in enumerate(gkf.split(A, yA, groups)):
    f_tr, f_va, _ = img_probe(tr, va)
    ex_tr, ex_va = extra_features(np.zeros(len(A))).iloc[tr].copy(), extra_features(np.zeros(len(A))).iloc[va].copy()
    ex_tr["img_adopt"], ex_va["img_adopt"] = f_tr, f_va
    line = f"fold {fold}:"
    for name, cfg in VARIANTS.items():
        cols_ex = [] if not cfg["extra"] else (["log_rescuer_listings"] if cfg["extra"] == "no_img" else list(ex_tr.columns))
        Xtr = pd.concat([XB.iloc[tr].reset_index(drop=True), ex_tr[cols_ex].reset_index(drop=True)], axis=1)
        Xva = pd.concat([XB.iloc[va].reset_index(drop=True), ex_va[cols_ex].reset_index(drop=True)], axis=1)
        ctr, cva = [CATS[i] for i in tr], [CATS[i] for i in va]
        m = Ordinal(use_cats=cfg["cats"]).fit(Xtr, texts.iloc[tr], ctr, yA[tr])
        oof[name][va] = m.proba(Xva, texts.iloc[va], cva)
        cut[name][va] = np.digitize(oof[name][va] @ np.arange(5), fit_cutoffs(m.proba(Xtr, texts.iloc[tr], ctr) @ np.arange(5), yA[tr]))
        line += f" {name[:2]} {qwk(yA[va], cut[name][va]):.3f} |"
    # heavier comparison: LightGBM on the same numbers plus raw breed/colour/state ids
    ids = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]
    Ltr = pd.concat([XB.iloc[tr].reset_index(drop=True), ex_tr.reset_index(drop=True), A[ids].iloc[tr].reset_index(drop=True)], axis=1)
    Lva = pd.concat([XB.iloc[va].reset_index(drop=True), ex_va.reset_index(drop=True), A[ids].iloc[va].reset_index(drop=True)], axis=1)
    g = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, verbose=-1, random_state=SEED).fit(Ltr, yA[tr])
    oof_lgb[va] = g.predict(Lva)
    cut_lgb[va] = np.digitize(oof_lgb[va], fit_cutoffs(g.predict(Ltr), yA[tr]))
    print(line, f"LightGBM {qwk(yA[va], cut_lgb[va]):.3f}")

def summary(P_, C_):
    p4 = P_[:, 4]
    return {"qwk": qwk(yA, C_), "logloss": float(-np.log(P_[np.arange(len(A)), yA].clip(1e-9)).mean()),
            "auc_long_wait": float(roc_auc_score(yA == 4, p4))}
abl = {k: summary(oof[k], cut[k]) for k in VARIANTS}
abl["LightGBM (same inputs, 600 trees)"] = {"qwk": qwk(yA, cut_lgb)}
abl["predict the most common class"] = {"qwk": 0.0, "logloss": float(-np.log((np.bincount(yA) / len(yA))[yA]).mean())}
print(pd.DataFrame(abl).T.round(3))

# %% [markdown]
# ### Calibration and error analysis
# The app shows the chance of waiting more than 100 days, so that probability has to be honest.

# %%
V2 = "v2: + photo appeal + image probe"
p4 = oof[V2][:, 4]; y4 = (yA == 4).astype(int)
calib = pd.DataFrame({"pred": p4, "actual": y4}).groupby(pd.qcut(p4, 10, duplicates="drop"), observed=True).mean()
print(calib.round(3))
err = pd.DataFrame({"type": np.where(A.Type == 2, "cat", "dog"), "age_band": pd.cut(A.Age, [-1, 3, 12, 36, 1000]),
                    "photo": np.where(has_img, "photo", "no photo"), "abs_err": np.abs(cut[V2] - yA)})
print(err.groupby(["type", "age_band"], observed=True).abs_err.agg(["mean", "count"]).round(2))
print(err.groupby("photo").abs_err.agg(["mean", "count"]).round(2))
res_adopt = {"qwk": abl[V2]["qwk"], "qwk_v1": abl["v1: listing facts + words"]["qwk"], "qwk_lightgbm": abl["LightGBM (same inputs, 600 trees)"]["qwk"],
             "qwk_baseline": 0.0, "logloss": abl[V2]["logloss"], "logloss_baseline": abl["predict the most common class"]["logloss"],
             "auc_long_wait": abl[V2]["auc_long_wait"]}

# %% [markdown]
# ### Final model and export

# %%
all_idx = np.arange(len(A))
f_all, _, probe = img_probe(all_idx, all_idx[:1])
ex_all = extra_features(f_all)
X_all = pd.concat([XB.reset_index(drop=True), ex_all], axis=1)
final = Ordinal().fit(X_all, texts, CATS, yA)
coef = pd.Series(final.w, index=final.features).sort_values()
print("linked to faster adoption:\n", coef.head(6).round(3), "\nslower:\n", coef.tail(6).round(3))
print("breed/state/colour effects:", sorted(zip(np.round(final.c, 3), final.cat_names))[:5], "...", sorted(zip(np.round(final.c, 3), final.cat_names))[-5:])

def name_map(df, idc, namec):
    return {} if df is None else {str(int(a)): str(b) for a, b in zip(df[idc], df[namec])}
bl, sl, cl = labels["BreedLabels"], labels["StateLabels"], labels["ColorLabels"]
breed_names = name_map(bl, "BreedID", "BreedName"); state_names = name_map(sl, "StateID", "StateName"); color_names = name_map(cl, "ColorID", "ColorName")
used_breeds = sorted({c.split(":")[1] for c in final.cat_names if c.startswith("breed")} | {"307"}, key=int)
breed_counts = A.Breed1.value_counts()
exp_a = {"kind": "ordinal", "trained": True, "version": 2, "features": final.features,
         "mean": [g5(x) for x in final.mean], "std": [g5(x) for x in final.std], "coef": [g5(x) for x in final.w],
         "intercept": 0.0, "thresholds": [g5(x) for x in final.t],
         "vocab": {str(k): g5(x) for k, x in zip(final.vocab, final.v) if abs(x) > 1e-3},
         "cats": {str(k): g5(x) for k, x in zip(final.cat_names, final.c) if abs(x) > 1e-3},
         "img_probe": {"coef": [g5(x) for x in probe.coef_], "intercept": g5(probe.intercept_)},
         "appeal_default": round(APPEAL_DEFAULT, 3),
         "labels": {"breed": {b: breed_names.get(b, b) for b in used_breeds},
                    "breed_type": {b: int(bl.set_index("BreedID").Type.get(int(b), 0)) for b in used_breeds} if bl is not None else {},
                    "state": state_names, "color": color_names},
         "metrics": {k: round(v, 4) for k, v in res_adopt.items()},
         "ablation": {k: {m: round(x, 4) for m, x in v.items()} for k, v in abl.items()}}
json.dump(exp_a, open(f"{OUT}/adoption.json", "w"), separators=(",", ":"))
print("adoption.json", os.path.getsize(f"{OUT}/adoption.json"), "bytes")

# %% [markdown]
# ## 4. Bot guard (unchanged from v1)
# There is no public log of donation-page sessions, so we simulate them and say so. Humans: time on page, pointer
# activity and keystrokes drawn from wide log-normal ranges, including fast mobile users who only tap. Bots: scripted
# checkouts (fast, little pointer activity, repeated amounts), headless bots that submit with no pointer at all,
# and "careful" bots that add fake mouse moves.
# The generator is documented below so anyone can change its assumptions.

# %%
rng = np.random.default_rng(SEED)
def sessions(n, kind):
    if kind == "human":
        secs = rng.lognormal(math.log(90), 0.9, n); moves = rng.poisson(np.clip(secs * rng.uniform(0.3, 3, n), 1, None))
        keys = rng.poisson(rng.choice([0, 3, 15], n)); clicks = rng.poisson(np.clip(secs / 15, 2, None)) + 2  # pick amount + pay
        phone = rng.random(n) < 0.4  # phone users: mostly taps, few pointer moves
        moves = np.where(phone, clicks + rng.poisson(3, n), np.maximum(moves, clicks))  # taps count as pointer activity
        recent = rng.choice([0, 0, 0, 1, 2], n); same = np.minimum(recent, rng.choice([0, 1, 1, 2], n))  # repeat donors
    elif kind == "script":
        secs = rng.lognormal(math.log(4), 0.7, n); moves = rng.poisson(1, n); keys = rng.poisson(1, n)
        clicks = rng.poisson(3, n) + 1; recent = rng.integers(0, 6, n); same = recent
    elif kind == "headless":  # submits the form directly, no pointer at all
        secs = rng.lognormal(math.log(2), 0.9, n); moves = np.zeros(n, int); keys = rng.poisson(0.5, n)
        clicks = rng.integers(0, 2, n); recent = rng.integers(0, 6, n); same = recent
    else:  # careful bot
        secs = rng.lognormal(math.log(25), 0.6, n); moves = rng.poisson(rng.uniform(5, 60, n))
        keys = rng.poisson(2, n); clicks = rng.poisson(6, n) + 1; recent = rng.integers(1, 6, n); same = np.minimum(recent, rng.integers(0, 6, n))
    scrolls = rng.poisson(np.clip(secs / 20, 0, None))
    return pd.DataFrame({"log_secs": np.log1p(secs), "log_pointer": np.log1p(moves), "log_keys": np.log1p(keys),
                         "clicks_per_min": clicks / np.maximum(secs / 60, 0.1), "scrolls": np.minimum(scrolls, 200) / 200,
                         "recent_checkouts": recent, "same_amount_repeats": same})
S = pd.concat([sessions(20000, "human"), sessions(6000, "script"), sessions(3000, "headless"), sessions(4000, "careful")],
              ignore_index=True)
yS = np.r_[np.zeros(20000), np.ones(13000)].astype(int)
Str, Ste, ytr, yte = train_test_split(S, yS, test_size=0.3, random_state=SEED, stratify=yS)
muS, sdS = Str.mean(), Str.std().replace(0, 1)
lr = LogisticRegression(max_iter=1000).fit((Str - muS) / sdS, ytr)
pS = lr.predict_proba((Ste - muS) / sdS)[:, 1]
fpr, tpr, thr = roc_curve(yte, pS)
i = np.searchsorted(fpr, 0.01)  # threshold that flags about 1% of humans
res_guard = {"auc": float(roc_auc_score(yte, pS)), "threshold": float(thr[i]), "human_flag_rate": float(fpr[i]),
             "bot_catch_rate": float(tpr[i])}
print(json.dumps(res_guard, indent=1))
exp_g = {"kind": "logistic", "trained": True, "features": list(S.columns), "mean": muS.round(6).tolist(),
         "std": sdS.round(6).tolist(), "coef": lr.coef_[0].round(6).tolist(), "intercept": round(float(lr.intercept_[0]), 6),
         "threshold": round(res_guard["threshold"], 4), "metrics": {k: round(v, 4) for k, v in res_guard.items()},
         "note": "Trained on simulated sessions; retrain on real logs after launch."}
json.dump(exp_g, open(f"{OUT}/guard.json", "w"))

# %% [markdown]
# ## 5. Export check
# Recomputes predictions from the exported JSON with the same arithmetic the browser uses (`app/js/models.js`).

# %%
def js_adoption(model, feats_row, text, cats, emb):
    x = dict(feats_row)
    x["img_adopt"] = float(np.dot(model["img_probe"]["coef"], emb) + model["img_probe"]["intercept"])
    z = (np.array([x[f] for f in model["features"]]) - np.array(model["mean"])) / np.array(model["std"])
    s = z @ np.array(model["coef"]) + sum(model["vocab"].get(w, 0) for w in set(tokenize(text)))
    s += sum(model["cats"].get(c, 0) for c in set(cats))
    cum = 1 / (1 + np.exp(-(np.array(model["thresholds"]) - s)))
    return np.diff(np.r_[0, cum, 1])
for k in (0, 1, 2):
    row = X_all.iloc[k].copy(); row["img_adopt"] = probe.predict(EA[k:k + 1])[0]
    py = final.proba(pd.DataFrame([row]), texts.iloc[[k]], [CATS[k]])[0]
    print(np.round(js_adoption(exp_a, row, texts.iloc[k], CATS[k], EA[k]), 3), np.round(py, 3))
ph = json.load(open(f"{OUT}/photo.json"))
print("photo:", round(float(np.dot(ph["coef"], EP[0]) + ph["intercept"]), 2), round(float(head.predict(EP[:1])[0]), 2))
for f in ("photo", "adoption", "guard"):
    print(f"\n===== {f}.json ({os.path.getsize(f'{OUT}/{f}.json')} bytes) =====")
    print(open(f"{OUT}/{f}.json").read())
