/* Sponsor Wall: the adoption model finds the pets most likely to wait longest,
 * turns the expected wait into a care-cost goal, and lets donors fund it.
 * A mock sponsor matches gifts from a capped pool. Pets here are synthetic. */
(function () {
  const esc = (t) => window.pawEsc(t);
  const RAISED = "pawboost.raised";
  // Typical days to adoption for each adoption-speed class (mid-points; class 4 capped at 130).
  const CLASS_DAYS = [0, 4, 20, 60, 130];
  // Daily care cost in RM (food, litter/shelter share). Documented in the notebook.
  const DAILY = { dog: 6, cat: 4 };
  const MED = { vaccinated: 80, dewormed: 20, sterilized: 150 };
  const MATCH = { name: "Kibble Kind Co. (mock sponsor)", pool: 500 };

  const raised = () => JSON.parse(localStorage.getItem(RAISED) || "{}");
  const addRaised = (id, amt) => { const r = raised(); r[id] = (r[id] || 0) + amt; localStorage.setItem(RAISED, JSON.stringify(r)); };

  const W = {};
  W.careGoal = function (pet, pred) {
    const expDays = pred.probs.reduce((a, p, k) => a + p * CLASS_DAYS[k], 0);
    const remaining = Math.max(30, Math.round(expDays - (pet.daysListed || 0) + 30));
    const med = ["vaccinated", "dewormed", "sterilized"].reduce((a, k) => a + (pet[k] === "yes" ? 0 : MED[k]), 0);
    const food = remaining * DAILY[pet.type];
    return { remaining, food, med, total: Math.round((food + med) / 10) * 10 };
  };

  W.ranked = async function () {
    const [model, pets] = await Promise.all([
      PawModels.load("adoption"),
      fetch("data/pets.json").then((r) => r.json()),
    ]);
    const r = raised();
    return pets.map((p) => {
      const pred = PawModels.predictAdoption(model, p);
      const goal = W.careGoal(p, pred);
      const got = r[p.id] || 0;
      return { pet: p, pred, goal, got, need: Math.max(0, goal.total - got), pLong: pred.probs[4] };
    }).sort((a, b) => b.pLong * b.need - a.pLong * a.need);
  };

  function card(x) {
    const p = x.pet;
    const pctDone = Math.min(100, Math.round((x.got / x.goal.total) * 100));
    return `<div class="card pet">
      <div class="avatar" aria-hidden="true">${p.type === "cat" ? "🐱" : "🐶"}</div>
      <h3>${esc(p.name)} <span class="badge ${x.pLong > 0.4 ? "warn" : ""}">${Math.round(x.pLong * 100)}% risk of a long wait</span></h3>
      <div class="small">${esc(p.shelter)} · ${p.age < 12 ? p.age + " months" : Math.round(p.age / 12) + " years"} · listed ${p.daysListed} days</div>
      <div class="small">${esc(p.description).slice(0, 110)}…</div>
      <div class="progress" aria-label="Funded ${pctDone}%"><div style="width:${pctDone}%"></div></div>
      <div class="small">RM ${x.got} of RM ${x.goal.total}: ${x.goal.remaining} days of food${x.goal.med ? " + RM " + x.goal.med + " vet care" : ""}</div>
      <button class="btn" data-id="${esc(p.id)}">Sponsor ${esc(p.name)}</button>
    </div>`;
  }

  window.renderWall = async function (view) {
    view.innerHTML = `<h1>Sponsor a pet who's waiting</h1>
      <p class="lead">Our model ranks pets by how likely they are to wait more than 100 days for a home, then turns that wait into a
      care budget. Your gift covers food and vet care until they're adopted.</p>
      <p class="notice">${esc(MATCH.name)} matches every gift 1:1 until its RM ${MATCH.pool} pool runs out.</p>
      <div class="grid three" id="pets"><p class="small">Loading…</p></div>`;
    const list = await W.ranked();
    const box = view.querySelector("#pets");
    box.innerHTML = list.map(card).join("");
    box.querySelectorAll("button[data-id]").forEach((b) => b.addEventListener("click", async () => {
      const x = list.find((y) => y.pet.id === b.dataset.id);
      const gifted = JSON.parse(localStorage.getItem("pawboost.gifted") || "{}");
      const usedMatch = Object.values(gifted).reduce((a, v) => a + v, 0);
      const left = Math.max(0, MATCH.pool - usedMatch);
      const entry = await PawCheckout.open({
        title: `Sponsor ${x.pet.name}`,
        purpose: `RM 6 feeds a dog for a day; RM 80 covers vaccinations. ${x.pet.name} still needs RM ${x.need}.`,
        amounts: [10, 30, 80], defaultAmount: 30, payee: x.pet.shelter,
        match: left > 0 ? `Your gift is matched by ${MATCH.name} (RM ${left} left in the pool).` : null,
      });
      if (!entry) return;
      const matched = Math.min(entry.amount, left);
      gifted[x.pet.id] = (gifted[x.pet.id] || 0) + matched;
      localStorage.setItem("pawboost.gifted", JSON.stringify(gifted));
      addRaised(x.pet.id, entry.amount + matched);
      window.renderWall(view);
    }));
  };

  window.renderShelter = function (view) {
    const l = PawCheckout.ledger();
    const gifts = l.filter((e) => e.kind === "gift");
    const blocked = l.filter((e) => e.kind === "blocked");
    const total = gifts.reduce((a, e) => a + e.amount, 0);
    const matched = Object.values(JSON.parse(localStorage.getItem("pawboost.gifted") || "{}")).reduce((a, v) => a + v, 0);
    view.innerHTML = `<h1>Shelter view</h1>
      <p class="lead">What a shelter sees: gifts, sponsor matching, and sessions the abuse guard stopped. Demo data lives on this device only.</p>
      <div class="grid three">
        <div class="card"><h3>RM ${total}</h3><div class="small">given by donors (simulated)</div></div>
        <div class="card"><h3>RM ${matched}</h3><div class="small">matched by sponsors (simulated)</div></div>
        <div class="card"><h3>${blocked.length}</h3><div class="small">checkouts stopped by the guard</div></div>
      </div>
      <h2>Activity</h2>
      ${l.length ? `<table class="simple"><thead><tr><th>When</th><th>What</th><th>Amount</th><th>Result</th></tr></thead><tbody>
        ${l.slice().reverse().slice(0, 50).map((e) => `<tr><td>${new Date(e.at).toLocaleString()}</td><td>${esc(e.purpose)}</td>
        <td>RM ${e.amount}</td><td>${e.kind === "gift" ? "Received" : "Stopped: " + esc(e.reason)}</td></tr>`).join("")}</tbody></table>`
        : `<p class="small">No activity yet. Try sponsoring a pet or buying a Boost kit.</p>`}
      <div class="row" style="margin-top:16px"><button class="btn ghost" id="reset">Reset demo data</button></div>`;
    view.querySelector("#reset").addEventListener("click", () => {
      ["pawboost.ledger", "pawboost.raised", "pawboost.gifted", "pawboost.checkouts"].forEach((k) => localStorage.removeItem(k));
      window.renderShelter(view);
    });
  };

  window.PawWall = W;
})();
