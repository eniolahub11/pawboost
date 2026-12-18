/* PawBoost models: everything runs in the browser.
 * Model files in /models are produced by the Kaggle notebook. Until a file says
 * "trained": true, the app shows a "placeholder model" badge.
 * Feature code here must match feature code in the notebook exactly. */
(function () {
  const M = {};
  const cache = {};

  M.load = async function (name) {
    if (cache[name]) return cache[name];
    const res = await fetch(`models/${name}.json`, { cache: "no-cache" });
    if (!res.ok) throw new Error(`Could not load model ${name}`);
    cache[name] = await res.json();
    return cache[name];
  };

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  function standardize(model, x) {
    return model.features.map((f, i) => {
      const v = x[f] ?? 0;
      const sd = model.std[i] || 1;
      return (v - model.mean[i]) / sd;
    });
  }

  function linearScore(model, x) {
    const z = standardize(model, x);
    let s = model.intercept || 0;
    for (let i = 0; i < z.length; i++) s += z[i] * model.coef[i];
    return s;
  }

  /* ---------- Text ---------- */
  M.tokenize = function (text) {
    return (text || "").toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
  };

  /* ---------- Adoption speed (ordinal model) ----------
   * Classes follow the PetFinder Adoption Prediction data:
   * 0 same day, 1 first week, 2 first month, 3 within 2-3 months, 4 not adopted after 100 days. */
  M.ADOPTION_LABELS = ["Same day", "Within a week", "Within a month", "In 2 to 3 months", "Over 100 days"];

  M.adoptionFeatures = function (p) {
    const words = M.tokenize(p.description);
    const nWords = p._descWords ?? words.length;
    const age = Math.max(0, Number(p.age) || 0);
    const fee = Math.max(0, Number(p.fee) || 0);
    const photos = Math.max(0, Number(p.photos) || 0);
    const qty = Math.max(1, Number(p.quantity) || 1);
    return {
      is_cat: p.type === "cat" ? 1 : 0,
      log_age: Math.log1p(age),
      age_le3: age <= 3 ? 1 : 0,
      breed_mixed: p.breed1 != null
        ? ((Number(p.breed1) === 307 || (Number(p.breed2) && Number(p.breed2) !== Number(p.breed1))) ? 1 : 0)
        : (p.breedMixed ? 1 : 0),
      gender_male: p.gender === "male" ? 1 : 0,
      gender_group: p.gender === "group" ? 1 : 0,
      size: Number(p.size) || 2,
      fur: Number(p.fur) || 1,
      vacc_yes: p.vaccinated === "yes" ? 1 : 0,
      vacc_unknown: p.vaccinated === "unsure" ? 1 : 0,
      dew_yes: p.dewormed === "yes" ? 1 : 0,
      dew_unknown: p.dewormed === "unsure" ? 1 : 0,
      ster_yes: p.sterilized === "yes" ? 1 : 0,
      ster_unknown: p.sterilized === "unsure" ? 1 : 0,
      health_minor: p.health === "minor" ? 1 : 0,
      health_serious: p.health === "serious" ? 1 : 0,
      log_qty: Math.log(qty),
      fee_free: fee === 0 ? 1 : 0,
      log_fee: Math.log1p(fee),
      log_photos: Math.log1p(photos),
      no_photo: photos === 0 ? 1 : 0,
      has_video: Number(p.videos) > 0 ? 1 : 0,
      log_desc_words: Math.log1p(nWords),
      desc_empty: nWords === 0 ? 1 : 0,
      // v2 inputs. A listing with no photo gets the training defaults (mean appeal, probe on a zero vector).
      log_rescuer_listings: Math.log1p(Math.max(1, Number(p.rescuerListings) || 1)),
      photo_appeal: (p.coverAppeal ?? (p._model && p._model.appeal_default) ?? 0) / 100,
    };
  };

  /* Breed, state and colour tokens, built the same way as cat_tokens() in the notebook. */
  M.catTokens = function (p) {
    const t = [];
    const b1 = Number(p.breed1) || 0, b2 = Number(p.breed2) || 0;
    if (b1) t.push(`breed:${b1}`);
    if (p.state) t.push(`state:${Number(p.state)}`);
    if (p.color1) t.push(`color:${Number(p.color1)}`);
    if (b2 && b2 !== b1) t.push(`breed2:${b2}`);
    if (Number(p.color2)) t.push(`color:${Number(p.color2)}`);
    return t;
  };

  function imgProbe(model, emb) {
    const pr = model.img_probe;
    if (!pr) return 0;
    let s = pr.intercept;
    if (emb) for (let i = 0; i < pr.coef.length; i++) s += pr.coef[i] * emb[i];
    return s;
  }

  M.predictAdoption = function (model, pet) {
    const x = M.adoptionFeatures({ ...pet, _model: model });
    x.img_adopt = imgProbe(model, pet.coverEmbedding);
    let s = linearScore(model, x);
    for (const c of new Set(M.catTokens(pet))) s += (model.cats && model.cats[c]) || 0;
    const seen = new Set(M.tokenize(pet.description));
    const wordHits = [];
    for (const w of seen) {
      const wt = model.vocab && model.vocab[w];
      if (wt) { s += wt; wordHits.push([w, wt]); }
    }
    // P(y <= k) = sigmoid(t_k - s), k = 0..3
    const cum = model.thresholds.map((t) => sigmoid(t - s));
    const probs = [cum[0]];
    for (let k = 1; k < cum.length; k++) probs.push(Math.max(0, cum[k] - cum[k - 1]));
    probs.push(Math.max(0, 1 - cum[cum.length - 1]));
    const expected = probs.reduce((a, p, k) => a + p * k, 0);
    let best = 0;
    probs.forEach((p, k) => { if (p > probs[best]) best = k; });
    wordHits.sort((a, b) => a[1] - b[1]); // most helpful (negative = faster) first
    return { probs, expected, label: best, score: s, wordHits };
  };

  /* Changes a rescuer can actually make, scored by the model.
   * These are associations in past listings, not guarantees. */
  M.ACTIONS = [
    { id: "photos", text: "Add more photos (5 or more)", applies: (p) => (Number(p.photos) || 0) < 5, apply: (p) => ({ ...p, photos: 5 }) },
    { id: "video", text: "Add a short video", applies: (p) => !(Number(p.videos) > 0), apply: (p) => ({ ...p, videos: 1 }) },
    { id: "desc", text: "Write a longer description (about 80 words: personality, habits, health)",
      applies: (p) => M.tokenize(p.description).length < 60,
      apply: (p) => ({ ...p, _descWords: 80 }) },
    { id: "vacc", text: "Vaccinate, or confirm vaccination status in the listing", applies: (p) => p.vaccinated !== "yes", apply: (p) => ({ ...p, vaccinated: "yes" }) },
    { id: "dew", text: "Deworm, or confirm deworming in the listing", applies: (p) => p.dewormed !== "yes", apply: (p) => ({ ...p, dewormed: "yes" }) },
    { id: "ster", text: "Sterilise, or confirm it in the listing", applies: (p) => p.sterilized !== "yes", apply: (p) => ({ ...p, sterilized: "yes" }) },
    { id: "fee", text: "Lower the adoption fee", applies: (p) => Number(p.fee) > 0, apply: (p) => ({ ...p, fee: 0 }) },
  ];

  M.suggest = function (model, pet) {
    const base = M.predictAdoption(model, pet);
    const out = [];
    for (const a of M.ACTIONS) {
      if (!a.applies(pet)) continue;
      const r = M.predictAdoption(model, a.apply(pet));
      const gainLong = base.probs[4] - r.probs[4]; // drop in chance of waiting 100+ days
      if (gainLong > 0.005) out.push({ id: a.id, text: a.text, gainLong, newProbs: r.probs });
    }
    out.sort((a, b) => b.gainLong - a.gainLong);
    return { base, tips: out.slice(0, 4) };
  };

  /* ---------- Photo: cheap quality features (used for hints) ---------- */
  M.photoFeatures = function (img) {
    const N = 128;
    const c = document.createElement("canvas");
    c.width = N; c.height = N;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, N, N);
    const d = ctx.getImageData(0, 0, N, N).data;
    const g = new Float32Array(N * N);
    let sum = 0, sum2 = 0, rg = [], yb = [];
    let centerSum = 0, centerN = 0;
    for (let i = 0, j = 0; i < d.length; i += 4, j++) {
      const r = d[i], gg = d[i + 1], b = d[i + 2];
      const y = 0.299 * r + 0.587 * gg + 0.114 * b;
      g[j] = y; sum += y; sum2 += y * y;
      rg.push(r - gg); yb.push(0.5 * (r + gg) - b);
      const px = j % N, py = (j / N) | 0;
      if (px > N / 4 && px < 3 * N / 4 && py > N / 4 && py < 3 * N / 4) { centerSum += y; centerN++; }
    }
    const n = N * N;
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    // Laplacian variance (sharpness) and edge density
    let lsum = 0, lsum2 = 0, edges = 0, cnt = 0;
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const k = y * N + x;
      const lap = 4 * g[k] - g[k - 1] - g[k + 1] - g[k - N] - g[k + N];
      lsum += lap; lsum2 += lap * lap; cnt++;
      if (Math.abs(lap) > 20) edges++;
    }
    const lmean = lsum / cnt;
    const lapVar = lsum2 / cnt - lmean * lmean;
    const ms = (a) => { const m = a.reduce((s, v) => s + v, 0) / a.length; const v = a.reduce((s, x) => s + (x - m) * (x - m), 0) / a.length; return [m, Math.sqrt(v)]; };
    const [rgm, rgs] = ms(rg), [ybm, ybs] = ms(yb);
    const colorfulness = Math.sqrt(rgs * rgs + ybs * ybs) + 0.3 * Math.sqrt(rgm * rgm + ybm * ybm);
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    return {
      brightness: mean / 255,
      contrast: std / 255,
      log_sharpness: Math.log1p(Math.max(0, lapVar)),
      edge_density: edges / cnt,
      colorfulness: colorfulness / 100,
      center_contrast: (centerSum / Math.max(1, centerN) - mean) / 255,
      aspect: w / Math.max(1, h),
      log_pixels: Math.log(Math.max(1, w * h)),
    };
  };

  /* Photo appeal. v2 ("embed_ridge"): ridge head on a pretrained image embedding, trained on Pawpularity.
   * The cheap features above are still computed for the "too dark / blurry" hints. */
  M.predictPhoto = async function (model, img, onProgress) {
    const x = M.photoFeatures(img);
    if (model.kind === "embed_ridge") {
      const emb = await PawEncoder.embed(model.encoder, img, onProgress);
      let s = model.intercept;
      for (let i = 0; i < model.coef.length; i++) s += model.coef[i] * emb[i];
      return { score: Math.max(0, Math.min(100, s)), features: x, embedding: emb };
    }
    const s = linearScore(model, x);
    return { score: Math.max(0, Math.min(100, s)), features: x, embedding: null };
  };

  /* ---------- Bot guard (logistic) ---------- */
  M.predictBot = function (model, session) {
    return sigmoid(linearScore(model, session));
  };

  window.PawModels = M;
})();
