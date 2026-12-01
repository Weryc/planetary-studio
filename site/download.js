// Collega i pulsanti di download ai file dell'ultima versione su GitHub e mette in evidenza
// quello adatto al sistema di chi visita. Se l'API non risponde, i link restano alla pagina
// Releases (che funziona sempre).
(function () {
  const REPO = "Weryc/planetary-studio";
  const it = document.documentElement.lang === "it";
  const T = it
    ? { for: "Scarica per", other: "Altri sistemi e versioni", mac: "macOS", win: "Windows", linux: "Linux", free: "Gratis · uso non commerciale" }
    : { for: "Download for", other: "Other systems and versions", mac: "macOS", win: "Windows", linux: "Linux", free: "Free · noncommercial use" };

  // Asset name endings, as built by .github/workflows/release.yml.
  const PATTERNS = {
    "mac-arm": /macos-apple-silicon\.dmg$/,
    "mac-intel": /macos-intel\.dmg$/,
    "mac-universal": /macos-universal\.dmg$/,
    "windows": /windows-x64\.zip$/,
    "linux": /linux-x86_64\.AppImage$/,
    "linux-tar": /linux-x86_64\.tar\.gz$/,
  };

  function detect() {
    const p = ((navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "").toLowerCase();
    const ua = navigator.userAgent.toLowerCase();
    if (/iphone|ipad|android/.test(ua)) return null; // phones: just point to the list
    if (p.includes("mac") || ua.includes("mac os")) return "mac-arm";
    if (p.includes("win") || ua.includes("windows")) return "windows";
    if (p.includes("linux") || ua.includes("linux")) return "linux";
    return null;
  }

  const mine = detect();
  const main = document.getElementById("main-dl");
  const label = document.getElementById("main-dl-label");
  const small = document.getElementById("main-dl-small");

  if (mine && main) {
    const name = mine.startsWith("mac") ? T.mac : mine === "windows" ? T.win : T.linux;
    label.textContent = T.for + " " + name;
    const card = document.querySelector('.dl[data-asset="' + mine + '"]');
    if (card) card.classList.add("mine");
  }

  function mb(bytes) { return (bytes / 1048576).toFixed(0) + " MB"; }

  fetch("https://api.github.com/repos/" + REPO + "/releases/latest")
    .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
    .then((rel) => {
      const version = rel.tag_name.replace(/^v/, "");
      document.querySelectorAll("[data-version]").forEach((el) => (el.textContent = version));
      const found = {};
      for (const a of rel.assets || []) {
        for (const [key, re] of Object.entries(PATTERNS)) if (re.test(a.name)) found[key] = a;
      }
      document.querySelectorAll("a[data-asset]").forEach((card) => {
        const a = found[card.dataset.asset];
        if (!a) return;
        card.href = a.browser_download_url;
        const s = card.querySelector(".size");
        if (s) s.textContent = "v" + version + " · " + mb(a.size);
      });
      if (mine && found[mine] && main) {
        main.href = found[mine].browser_download_url;
        small.textContent = "v" + version + " · " + mb(found[mine].size) + " · " + T.free;
      }
    })
    .catch(() => { /* keep the Releases links */ });
})();
