/* Listing Coach: predicts how long a listing is likely to wait, suggests changes
 * that shorten the wait, picks the best photo, and builds a shareable "Boost kit". */
(function () {
  const esc = (t) => window.pawEsc(t);
  const pct = (p) => Math.round(p * 100) + "%";

  const FORM = `
  <h1>Listing Coach</h1>
  <p class="lead">Describe a rescue pet the way you would list it. The coach estimates how long the listing is
  likely to wait, based on about 15,000 past PetFinder.my listings, and shows the changes that help most.</p>
  <div class="grid two">
    <form class="coach card" id="coachForm" autocomplete="off">
      <div class="pair">
        <div><label>Name<input name="name" maxlength="40" placeholder="e.g. Mochi"></label></div>
        <div><label>Species<select name="type"><option value="dog">Dog</option><option value="cat">Cat</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>Age (months)<input name="age" type="number" min="0" max="240" value="6"></label></div>
        <div><label>Gender<select name="gender"><option value="male">Male</option><option value="female">Female</option><option value="group">Group of pets</option></select></label></div>
      </div>
      <div class="pair" id="breedRow">
        <div><label>Breed<select name="breed1"></select></label></div>
        <div><label>Second breed (if mixed)<select name="breed2"><option value="0">None</option></select></label></div>
      </div>
      <div class="pair" id="colourRow">
        <div><label>Main colour<select name="color1"></select></label></div>
        <div><label>Second colour<select name="color2"><option value="0">None</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>State<select name="state"></select></label></div>
        <div><label>Pets you have listed before (this one included)<input name="rescuerListings" type="number" min="1" max="500" value="1"></label></div>
      </div>
      <div class="pair">
        <div><label>Size when grown<select name="size"><option value="1">Small</option><option value="2" selected>Medium</option><option value="3">Large</option><option value="4">Extra large</option></select></label></div>
        <div><label>Fur<select name="fur"><option value="1">Short</option><option value="2">Medium</option><option value="3">Long</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>Health<select name="health"><option value="healthy">Healthy</option><option value="minor">Minor injury</option><option value="serious">Serious injury</option></select></label></div>
        <div><label>Vaccinated<select name="vaccinated"><option value="yes">Yes</option><option value="no">No</option><option value="unsure">Not sure</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>Dewormed<select name="dewormed"><option value="yes">Yes</option><option value="no">No</option><option value="unsure">Not sure</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>Sterilised<select name="sterilized"><option value="yes">Yes</option><option value="no" selected>No</option><option value="unsure">Not sure</option></select></label></div>
      </div>
      <div class="pair">
        <div><label>How many pets in this listing<input name="quantity" type="number" min="1" max="20" value="1"></label></div>
      </div>
      <div class="pair">
        <div><label>Adoption fee (RM)<input name="fee" type="number" min="0" max="3000" value="0"></label></div>
      </div>
      <div class="pair">
        <div><label>Videos<input name="videos" type="number" min="0" max="10" value="0"></label></div>
        <div></div>
      </div>
      <label>Description<textarea name="description" maxlength="3000" placeholder="Personality, habits, health, who they get along with..."></textarea></label>
      <label>Photos, cover photo first (they stay on your device)<input name="photoFiles" type="file" accept="image/*" multiple></label>
      <div class="row" style="margin-top:14px"><button class="btn" type="submit">Check this listing</button>
      <span class="small" id="modelBadge"></span></div>
    </form>
    <div id="coachResult" class="card" aria-live="polite">
      <h3>Results</h3><p class="small">Fill in the form and press "Check this listing".</p>
    </div>
  </div>`;

  function readForm(form) {
    const f = new FormData(form);
    const files = form.photoFiles.files;
    return {
      name: (f.get("name") || "").trim() || "This pet",
      type: f.get("type"), age: f.get("age"), gender: f.get("gender"),
      breed1: f.get("breed1") || null, breed2: f.get("breed2") || 0, color1: f.get("color1") || 0,
      color2: f.get("color2") || 0, state: f.get("state") || 0, rescuerListings: f.get("rescuerListings"),
      breedMixed: f.get("breed1") ? null : true, size: f.get("size"), fur: f.get("fur"),
      health: f.get("health"), vaccinated: f.get("vaccinated"), dewormed: f.get("dewormed"),
      sterilized: f.get("sterilized"), quantity: f.get("quantity"), fee: f.get("fee"),
      videos: f.get("videos"), description: f.get("description") || "",
      photos: files.length, files,
    };
  }

  function bars(probs) {
    return `<div class="bars">${probs.map((p, k) => `
      <div class="bar"><span>${PawModels.ADOPTION_LABELS[k]}</span>
      <div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span>${pct(p)}</span></div>`).join("")}</div>`;
  }

  function verdict(r) {
    const long = r.probs[4];
    if (long >= 0.45) return `High risk of a long wait: ${pct(long)} chance of over 100 days.`;
    if (long >= 0.25) return `Some risk of a long wait: ${pct(long)} chance of over 100 days.`;
    return `Good outlook: only ${pct(long)} chance of over 100 days.`;
  }

  function loadImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => resolve({ img, url, name: file.name });
      img.onerror = reject;
      img.src = url;
    });
  }

  async function scorePhotos(files, status) {
    if (!files || !files.length) return [];
    const model = await PawModels.load("photo");
    const mb = model.encoder ? model.encoder.size_mb : 0;
    const progress = (got, total) => {
      if (status) status.textContent = `Downloading the photo model, once: ${(got / 1e6).toFixed(0)} of ${(total ? total / 1e6 : mb).toFixed(0)} MB`;
    };
    const list = [];
    let i = 0;
    for (const f of Array.from(files).slice(0, 12)) {
      try {
        const im = await loadImage(f);
        if (status) status.textContent = `Checking photo ${i + 1} of ${Math.min(files.length, 12)}…`;
        list.push({ ...im, order: i, ...(await PawModels.predictPhoto(model, im.img, progress)) });
      } catch (e) {
        if (!list.length && model.kind === "embed_ridge" && e && /model/i.test(e.message || "")) throw e;
      }
      i++;
    }
    return list;
  }

  function photoTips(p) {
    const t = [];
    if (p.features.brightness < 0.3) t.push("too dark");
    if (p.features.log_sharpness < 4) t.push("blurry");
    if (p.features.contrast < 0.12) t.push("flat lighting");
    return t;
  }

  async function run(form, out) {
    const pet = readForm(form);
    const model = await PawModels.load("adoption");
    const status = out.querySelector(".small");
    let photos = [], photoErr = null;
    try { photos = await scorePhotos(pet.files, status); } catch (e) { photoErr = e; }
    const cover = photos.find((p) => p.order === 0) || photos[0];
    if (cover) { pet.coverAppeal = cover.score; pet.coverEmbedding = cover.embedding; }
    const { base, tips } = PawModels.suggest(model, pet);
    photos.sort((a, b) => b.score - a.score);
    const best = photos[0];
    if (best && cover && best !== cover) {
      const alt = PawModels.predictAdoption(model, { ...pet, coverAppeal: best.score, coverEmbedding: best.embedding });
      const gainLong = base.probs[4] - alt.probs[4];
      if (gainLong > 0.005) tips.unshift({ id: "cover", text: `Use "${best.name}" as the cover photo`, gainLong, newProbs: alt.probs });
    }
    const photoModel = photos.length ? await PawModels.load("photo") : null;
    const helpful = base.wordHits.filter(([, w]) => w < 0).slice(0, 4).map(([w]) => esc(w));

    out.innerHTML = `
      <h3>${esc(pet.name)}: likely wait</h3>
      <p class="verdict">${verdict(base)}</p>
      ${bars(base.probs)}
      <h3 style="margin-top:16px">Changes that help most</h3>
      ${tips.length ? `<ol class="tips">${tips.map((t) => `<li>${esc(t.text)}: <span class="gain">−${pct(t.gainLong)}</span> chance of a 100+ day wait</li>`).join("")}</ol>`
        : `<p class="small">This listing already has the things the model looks for.</p>`}
      ${helpful.length ? `<p class="small">Words in your description that go with faster adoptions: ${helpful.join(", ")}</p>` : ""}
      <p class="small">These come from patterns in past listings, so treat them as likely effects rather than promises.</p>
      ${photos.length ? `<h3 style="margin-top:16px">Photo check</h3>
        <div class="photos">${photos.map((p, i) => `<div class="photo ${i === 0 ? "best" : ""}">
          <img src="${p.url}" alt="${esc(p.name)}"><div>${i === 0 ? "<strong>Best cover</strong><br>" : ""}${p.order === 0 ? '<span class="small">Current cover</span><br>' : ""}Appeal ${p.score.toFixed(0)}/100
          ${photoTips(p).length ? `<br><span class="small">${photoTips(p).join(", ")}</span>` : ""}</div></div>`).join("")}</div>
        ${photoModel && !photoModel.trained ? `<p class="small"><span class="badge warn">Placeholder photo model</span></p>` : ""}` : ""}
      ${photoErr ? `<p class="notice bad">The photo check could not run: ${esc(photoErr.message)}. The wait estimate above leaves the photo out.</p>` : ""}
      <h3 style="margin-top:16px">Boost kit</h3>
      <p class="small">A ready-to-share adoption card and captions for social media. Pay what you want; the money goes to your
      shelter's care fund. Rescuers who can't pay can still download it.</p>
      <div class="row"><button class="btn" id="kitPay">Get the kit and donate</button>
      <button class="btn ghost" id="kitFree">Get it free</button></div>
      <div id="kit"></div>`;

    const makeKit = () => buildKit(pet, base, photos[0], out.querySelector("#kit"));
    out.querySelector("#kitFree").addEventListener("click", makeKit);
    out.querySelector("#kitPay").addEventListener("click", async () => {
      const entry = await PawCheckout.open({
        title: `Boost kit for ${pet.name}`, purpose: "Pay what you want. 100% goes to the shelter's care fund.",
        amounts: [5, 10, 20], defaultAmount: 10, payee: "Your shelter's care fund (demo)",
      });
      if (entry) makeKit();
    });
  }

  function captions(pet, r) {
    const sp = pet.type === "cat" ? "cat" : "dog";
    const age = Number(pet.age) < 12 ? `${pet.age}-month-old` : `${Math.round(Number(pet.age) / 12)}-year-old`;
    const care = [pet.vaccinated === "yes" && "vaccinated", pet.dewormed === "yes" && "dewormed", pet.sterilized === "yes" && "sterilised"].filter(Boolean);
    return [
      `Meet ${pet.name}, a ${age} ${sp} looking for a home${care.length ? " (" + care.join(", ") + ")" : ""}. Could that be you? 🐾`,
      `${pet.name} is ready for a sofa of their own. Share this to help them find a family!`,
      r.probs[4] > 0.3 ? `${pet.name} has been overlooked so far. One share could change that. ❤️` : `${pet.name} won't be single for long. Say hi before someone else does!`,
    ];
  }

  function buildKit(pet, r, bestPhoto, target) {
    const c = document.createElement("canvas");
    c.width = 1080; c.height = 1080;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fffaf4"; ctx.fillRect(0, 0, 1080, 1080);
    if (bestPhoto) {
      const im = bestPhoto.img, s = Math.max(1080 / im.width, 820 / im.height);
      ctx.drawImage(im, (1080 - im.width * s) / 2, (820 - im.height * s) / 2, im.width * s, im.height * s);
    } else {
      ctx.font = "320px serif"; ctx.textAlign = "center"; ctx.fillText(pet.type === "cat" ? "🐱" : "🐶", 540, 560);
    }
    ctx.fillStyle = "#e0457b"; ctx.fillRect(0, 820, 1080, 260);
    ctx.fillStyle = "#fff"; ctx.textAlign = "left";
    ctx.font = "bold 84px system-ui, sans-serif"; ctx.fillText(`Adopt ${pet.name}`.slice(0, 22), 56, 930);
    ctx.font = "40px system-ui, sans-serif"; ctx.fillText("Ask your local shelter about me", 56, 1000);
    const url = c.toDataURL("image/png");
    const caps = captions(pet, r);
    target.innerHTML = `<div class="card" style="margin-top:12px">
      <img src="${url}" alt="Adoption card" style="width:100%;border-radius:10px">
      <div class="row" style="margin-top:8px"><a class="btn secondary" download="${esc(pet.name)}-adoption-card.png" href="${url}">Download card</a></div>
      <h3 style="margin-top:12px">Captions</h3><ul>${caps.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div>`;
  }

  /* Breed, colour and state lists come from the label files shipped with the competition data,
   * via adoption.json. Without them (placeholder model) the rows are hidden. */
  function fillLabels(form, m) {
    const L = m.labels;
    if (!L || !L.breed) {
      ["breedRow", "colourRow"].forEach((id) => form.querySelector("#" + id).remove());
      form.state.closest("div").remove();
      return;
    }
    const opts = (obj, keep) => Object.entries(obj).filter(([k]) => !keep || keep(k))
      .sort((a, b) => a[1].localeCompare(b[1])).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
    const breeds = () => {
      const t = form.type.value === "cat" ? 2 : 1;
      const keep = (k) => !L.breed_type || !L.breed_type[k] || L.breed_type[k] === t;
      form.breed1.innerHTML = opts(L.breed, keep);
      form.breed2.innerHTML = `<option value="0">None</option>` + opts(L.breed, keep);
      const dflt = t === 1 ? "307" : (L.breed["266"] ? "266" : null);
      if (dflt && L.breed[dflt]) form.breed1.value = dflt;
    };
    breeds();
    form.type.addEventListener("change", breeds);
    form.color1.innerHTML = opts(L.color);
    form.color2.innerHTML = `<option value="0">None</option>` + opts(L.color);
    form.state.innerHTML = opts(L.state);
    const kl = Object.entries(L.state).find(([, v]) => /kuala lumpur/i.test(v));
    if (kl) form.state.value = kl[0];
  }

  window.renderCoach = async function (view) {
    view.innerHTML = FORM;
    const form = view.querySelector("#coachForm");
    const out = view.querySelector("#coachResult");
    try {
      const m = await PawModels.load("adoption");
      fillLabels(form, m);
      view.querySelector("#modelBadge").innerHTML = m.trained
        ? `<span class="badge">Model checked on held-out listings</span>`
        : `<span class="badge warn">Placeholder model (training in progress)</span>`;
    } catch (e) { /* shown on submit */ }
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      out.innerHTML = `<p class="small">Checking…</p>`;
      try { await run(form, out); }
      catch (err) { out.innerHTML = `<p class="notice bad">Something went wrong: ${esc(err.message)}</p>`; }
    });
  };
})();
