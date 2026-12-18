/* Simulated checkout. No card details are asked for and no money moves.
 * In production this is where a payment provider's hosted checkout would open,
 * paying the shelter's own account directly (PawBoost never holds funds). */
(function () {
  const C = {};
  const LEDGER = "pawboost.ledger";

  C.ledger = () => JSON.parse(localStorage.getItem(LEDGER) || "[]");
  C.add = (entry) => {
    const l = C.ledger();
    l.push({ ...entry, at: new Date().toISOString() });
    localStorage.setItem(LEDGER, JSON.stringify(l));
  };

  C.formatRM = (n) => "RM " + Number(n).toFixed(0);
  const esc = (t) => String(t).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  window.pawEsc = esc;

  /* opts: { title, purpose, amounts:[..], defaultAmount, payee, match } -> Promise<entry|null> */
  C.open = function (opts) {
    return new Promise((resolve) => {
      let amount = opts.defaultAmount ?? opts.amounts[0];
      const back = document.createElement("div");
      back.className = "modal-back";
      back.innerHTML = `
        <div class="modal" role="dialog" aria-modal="true" aria-label="${esc(opts.title)}">
          <h3>${esc(opts.title)}</h3>
          <p class="small">${esc(opts.purpose)}</p>
          <div class="amounts">${opts.amounts.map((a) => `<button type="button" data-a="${a}">${C.formatRM(a)}</button>`).join("")}</div>
          <label class="small">Other amount (RM)
            <input type="number" min="1" max="1000" step="1" class="other" style="width:100%;padding:8px;border:1px solid #eadfd3;border-radius:10px">
          </label>
          <input class="hp" name="website" tabindex="-1" autocomplete="off" aria-hidden="true">
          ${opts.match ? `<p class="notice">${esc(opts.match)}</p>` : ""}
          <p class="small">Goes to: <strong>${esc(opts.payee)}</strong>. <span class="badge warn">Simulated payment</span></p>
          <div class="row" style="justify-content:flex-end;margin-top:12px">
            <button type="button" class="btn ghost cancel">Cancel</button>
            <button type="button" class="btn pay">Give ${C.formatRM(amount)}</button>
          </div>
          <div class="msg"></div>
        </div>`;
      document.body.appendChild(back);
      const pay = back.querySelector(".pay");
      const other = back.querySelector(".other");
      const sync = () => {
        back.querySelectorAll(".amounts button").forEach((b) => b.classList.toggle("on", Number(b.dataset.a) === amount));
        pay.textContent = `Give ${C.formatRM(amount)}`;
        pay.disabled = !(amount >= 1 && amount <= 1000);
      };
      back.querySelectorAll(".amounts button").forEach((b) => b.addEventListener("click", () => { amount = Number(b.dataset.a); other.value = ""; sync(); }));
      other.addEventListener("input", () => { amount = Math.round(Number(other.value)); sync(); });
      const close = (val) => { back.remove(); resolve(val); };
      back.querySelector(".cancel").addEventListener("click", () => close(null));
      back.addEventListener("click", (e) => { if (e.target === back) close(null); });
      pay.addEventListener("click", async () => {
        pay.disabled = true;
        const verdict = await PawGuard.check({ amount, honeypot: back.querySelector(".hp").value });
        const msg = back.querySelector(".msg");
        if (!verdict.ok) {
          msg.innerHTML = `<p class="notice bad">${verdict.reason}</p>`;
          C.add({ kind: "blocked", amount, purpose: opts.title, payee: opts.payee, botScore: verdict.botScore, reason: verdict.reason });
          return;
        }
        PawGuard.record(amount);
        const entry = { kind: "gift", amount, purpose: opts.title, payee: opts.payee, botScore: verdict.botScore };
        C.add(entry);
        msg.innerHTML = `<p class="notice">Thank you! (Simulated: no money moved.)</p>`;
        setTimeout(() => close(entry), 900);
      });
      sync();
      pay.focus();
    });
  };

  window.PawCheckout = C;
})();
