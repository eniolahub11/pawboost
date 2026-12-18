(function () {
  const view = document.getElementById("view");

  function home(v) {
    v.innerHTML = `
      <h1>Help rescue pets get adopted, and funded while they wait</h1>
      <p class="lead">PawBoost gives rescuers free AI tools that make adoption listings work harder, and points donors at the pets
      who need help most. Every model runs on your own device, so it costs shelters nothing to run.</p>
      <div class="grid two" style="margin-top:20px">
        <div class="card"><h3>For rescuers: Listing Coach</h3>
          <p>See how long a listing is likely to wait, which changes shorten that wait, and which photo to use as the cover.
          Get a ready-to-share adoption card and pay what you want into your shelter's care fund.</p>
          <a class="btn" href="#/coach">Check a listing</a></div>
        <div class="card"><h3>For donors: Sponsor a pet</h3>
          <p>Fund food and vet care for the pets our model expects to wait longest. Sponsors match your gift.</p>
          <a class="btn secondary" href="#/wall">See who's waiting</a></div>
      </div>`;
  }

  async function how(v) {
    let a = null, p = null, g = null;
    try { [a, p, g] = await Promise.all(["adoption", "photo", "guard"].map((n) => PawModels.load(n))); } catch (e) { }
    const m = (x, key, fmt) => (x && x.trained && x.metrics && x.metrics[key] != null ? fmt(x.metrics[key]) : "pending");
    v.innerHTML = `
      <h1>How it works</h1>
      <h2>Models</h2>
      <table class="simple"><thead><tr><th>Model</th><th>Trained on</th><th>Held-out result</th></tr></thead><tbody>
        <tr><td>Adoption wait (ordinal regression on listing details, description words, breed, state, colour and the cover photo)</td><td>PetFinder.my Adoption Prediction, 14,993 listings</td>
          <td>Quadratic weighted kappa ${m(a, "qwk", (x) => x.toFixed(3))} ; long-wait ROC AUC ${m(a, "auc_long_wait", (x) => x.toFixed(3))} (listing facts and words only ${m(a, "qwk_v1", (x) => x.toFixed(3))}; LightGBM ${m(a, "qwk_lightgbm", (x) => x.toFixed(3))})</td></tr>
        <tr><td>Photo appeal (pretrained image encoder, ${p && p.encoder ? window.pawEsc(p.encoder.repo.split("/").pop()) + ", " + p.encoder.size_mb + " MB, " : ""}plus a ridge head)</td><td>PetFinder.my Pawpularity, 9,912 photos</td>
          <td>RMSE ${m(p, "rmse", (x) => x.toFixed(2))} (predict-the-mean ${m(p, "rmse_baseline", (x) => x.toFixed(2))}); picks the better of two photos ${m(p, "pair_accuracy_gap20", (x) => Math.round(x * 100) + "%")} of the time when their scores differ by 20 or more</td></tr>
        <tr><td>Bot guard (logistic regression on session behaviour)</td><td>Human sessions plus documented synthetic bots</td>
          <td>ROC AUC ${m(g, "auc", (x) => x.toFixed(3))}</td></tr>
      </tbody></table>
      <p class="small">Full training, validation and error analysis are in the public Kaggle notebook.</p>
      <h2>Where the money goes</h2>
      <p>Donors and rescuers pay the shelter directly through the shelter's own payment link; PawBoost never holds money.
      Sponsors fund matching pools in exchange for being thanked on the wall. In this demo every payment is simulated.</p>
      <h2>What it costs to run</h2>
      <p>A static website and small model files (well under 1 MB of our own). The image model is downloaded from the
      Hugging Face hub once per device, only when someone checks a photo, and inference runs in each visitor's browser.
      Free static hosting covers the rest, so the cost per 1,000 users is about RM 0.</p>
      <h2>Safeguards</h2>
      <p>A hidden honeypot field, a per-device limit of 5 checkouts in 10 minutes, and a bot-score model on session behaviour.
      No live PetFinder.my data is used or requested.</p>`;
  }

  const routes = { "": home, coach: window.renderCoach, wall: window.renderWall, shelter: window.renderShelter, how };

  async function route() {
    const key = (location.hash.replace(/^#\/?/, "").split("?")[0]) || "";
    const fn = routes[key] || home;
    document.querySelectorAll(".topbar nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#/" + key));
    try { await fn(view); } catch (e) { view.innerHTML = `<p class="notice bad">This page could not load: ${window.pawEsc(e.message)}</p>`; }
    view.focus();
  }

  addEventListener("hashchange", route);
  route();
})();
