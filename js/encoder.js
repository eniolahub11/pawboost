/* PawBoost image encoder: a small pretrained ONNX vision model, run in the browser with onnxruntime-web.
 * The model file comes from the Hugging Face hub the first time a photo is checked, and is kept in the
 * browser cache after that. Preprocessing follows models/photo.json, which the Kaggle notebook writes
 * from the model's own preprocessor_config.json, so the browser repeats what was used in training. */
(function () {
  const ORT_VERSION = "1.20.1";
  const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const CACHE = "pawboost-encoder-v1";
  const E = {};
  let sessionPromise = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (window.ort) return resolve();
      const s = document.createElement("script");
      s.src = src; s.async = true; s.crossOrigin = "anonymous";
      s.onload = () => resolve(); s.onerror = () => reject(new Error("Could not load the image model runtime"));
      document.head.appendChild(s);
    });
  }

  async function fetchModel(url, onProgress) {
    let cache = null;
    try { cache = await caches.open(CACHE); } catch (e) { /* private mode: no cache */ }
    if (cache) {
      const hit = await cache.match(url);
      if (hit) return new Uint8Array(await hit.arrayBuffer());
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not download the image model (${res.status})`);
    const total = Number(res.headers.get("content-length")) || 0;
    const reader = res.body.getReader();
    const parts = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      if (onProgress) onProgress(got, total);
    }
    const buf = new Uint8Array(got);
    let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
    if (cache) { try { await cache.put(url, new Response(buf)); } catch (e) { /* quota: skip */ } }
    return buf;
  }

  E.modelUrl = (enc) => `https://huggingface.co/${enc.repo}/resolve/main/${enc.file}`;

  E.session = function (enc, onProgress) {
    if (!sessionPromise) {
      sessionPromise = (async () => {
        await loadScript(ORT_BASE + "ort.min.js");
        window.ort.env.wasm.wasmPaths = ORT_BASE;
        window.ort.env.wasm.numThreads = 1; // static hosting has no cross-origin isolation headers
        const bytes = await fetchModel(E.modelUrl(enc), onProgress);
        return window.ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      })().catch((e) => { sessionPromise = null; throw e; });
    }
    return sessionPromise;
  };

  /* Resize the shortest edge, centre-crop, scale, normalise, channels first. Same steps as preprocess() in
   * the notebook. The canvas uses its own smoothing rather than PIL's bicubic filter; the notebook measures
   * how much that moves the score (drift_mean_abs in photo.json). */
  E.preprocess = function (img, pre) {
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const s = pre.resize_shortest / Math.min(w, h);
    const nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
    const c = pre.crop, left = Math.floor((nw - c) / 2), top = Math.floor((nh - c) / 2);
    const cv = document.createElement("canvas");
    cv.width = c; cv.height = c;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, -left, -top, nw, nh);
    const d = ctx.getImageData(0, 0, c, c).data;
    const out = new Float32Array(3 * c * c);
    const plane = c * c;
    for (let i = 0, j = 0; j < plane; i += 4, j++) {
      for (let ch = 0; ch < 3; ch++) out[ch * plane + j] = (d[i + ch] * pre.rescale - pre.mean[ch]) / pre.std[ch];
    }
    return out;
  };

  /* Returns the unit-length embedding of one image. */
  E.embed = async function (enc, img, onProgress) {
    const sess = await E.session(enc, onProgress);
    const c = enc.pre.crop;
    const input = new window.ort.Tensor("float32", E.preprocess(img, enc.pre), [1, 3, c, c]);
    const outName = sess.outputNames.includes(enc.output) ? enc.output : sess.outputNames[0];
    const res = await sess.run({ [sess.inputNames[0]]: input }, [outName]);
    const t = res[outName];
    const dim = t.dims[t.dims.length - 1];
    const v = Array.from(t.data.slice(0, dim)); // [1, D] or [1, tokens, D]: first row / first token
    const n = Math.sqrt(v.reduce((a, x) => a + x * x, 0)) || 1;
    return v.map((x) => x / n);
  };

  window.PawEncoder = E;
})();
