/* Abuse guard: cheap, on-device checks before any (simulated) payment or reward.
 * 1. Honeypot field (bots fill hidden fields).
 * 2. Device rate limit (max N checkouts per window).
 * 3. Bot score from a small logistic model on session behaviour,
 *    trained in the notebook on labelled human and synthetic bot sessions. */
(function () {
  const G = {};
  const START = performance.now();
  const s = { pointerMoves: 0, keys: 0, clicks: 0, scrolls: 0, focusChanges: 0 };
  // Pointer activity: mouse moves, taps and touch drags all count, so phone users aren't flagged.
  ["pointermove", "pointerdown", "touchmove"].forEach((ev) => addEventListener(ev, () => s.pointerMoves++, { passive: true }));
  addEventListener("keydown", () => s.keys++, { passive: true });
  addEventListener("click", () => s.clicks++, { passive: true });
  addEventListener("scroll", () => s.scrolls++, { passive: true });
  addEventListener("visibilitychange", () => s.focusChanges++);

  const RATE_KEY = "pawboost.checkouts";
  G.RATE_MAX = 5;
  G.RATE_WINDOW_MS = 10 * 60 * 1000;

  function recent() {
    const now = Date.now();
    const list = JSON.parse(localStorage.getItem(RATE_KEY) || "[]").filter((t) => now - t.at < G.RATE_WINDOW_MS);
    return list;
  }

  G.sessionFeatures = function (amount) {
    const secs = (performance.now() - START) / 1000;
    const list = recent();
    const sameAmount = list.filter((t) => t.amount === amount).length;
    return {
      log_secs: Math.log1p(secs),
      log_pointer: Math.log1p(s.pointerMoves),
      log_keys: Math.log1p(s.keys),
      clicks_per_min: s.clicks / Math.max(secs / 60, 0.1),
      scrolls: Math.min(s.scrolls, 200) / 200,
      recent_checkouts: list.length,
      same_amount_repeats: sameAmount,
    };
  };

  /* Returns { ok, reason, botScore } */
  G.check = async function ({ amount, honeypot }) {
    if (honeypot) return { ok: false, reason: "Blocked: automated form filling detected.", botScore: 1 };
    if (recent().length >= G.RATE_MAX) {
      return { ok: false, reason: "Too many checkouts from this device in 10 minutes. Please try again later.", botScore: null };
    }
    let botScore = null;
    try {
      const model = await PawModels.load("guard");
      botScore = PawModels.predictBot(model, G.sessionFeatures(amount));
      if (botScore > (model.threshold ?? 0.8)) {
        return { ok: false, reason: "This session looks automated, so it was held for review.", botScore };
      }
    } catch (e) {
      console.warn("guard model unavailable", e);
    }
    return { ok: true, botScore };
  };

  G.record = function (amount) {
    const list = recent();
    list.push({ at: Date.now(), amount });
    localStorage.setItem(RATE_KEY, JSON.stringify(list));
  };

  window.PawGuard = G;
})();
