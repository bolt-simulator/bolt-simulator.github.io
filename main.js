// News on the landing page, newest first: [date, text, link]. An update with its own write-up is a Markdown file in
// news/ (copy news/_template.md), linked as "news/post.html?p=<name>"; others can link anywhere, or nowhere (null)
const news = [
  [
    "Dec 2026",
    "Bolt meets gradients!",
    "news/post.html?p=gradients",
  ],
  [
    "Dec 2026",
    "Bolt can now generate optimized CUDA code for a huge speedup.",
    "news/post.html?p=fused-cuda",
  ],
];
document.getElementById("news").innerHTML = news
  .slice(0, 4)
  .map(([d, t, l]) => {
    const inner = `<time>${d}</time><span>${t}</span>`;
    if (!l) return `<li>${inner}</li>`;
    const ext = /^https?:/.test(l) ? ' target="_blank"' : "";
    return `<li><a href="${l}"${ext}>${inner}<span class="arr">→</span></a></li>`;
  })
  .join("");

const demos = [
  ["100m", "100M Dash"],
  ["400m", "400M Dash"],
  ["100m_hurdles", "100M Hurdles"],
  ["backpedal", "Backpedal"],
  ["tight_hamstrings", "100M Dash (with tight hamstrings)"],
  ["carioca", "Carioca"],
  ["hop", "One-Legged Hop"],
  ["long_jump", "Long Jump"],
  ["high_jump", "High Jump"],
];
document.getElementById("grid").innerHTML = demos
  .map(
    ([f, n]) =>
      `<figure><video muted loop playsinline preload="metadata" src="assets/demos/${f}.mp4?v=2"></video><figcaption>${n}</figcaption></figure>`,
  )
  .join("");
const io = new IntersectionObserver(
  (es) =>
    es.forEach((e) =>
      e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause(),
    ),
  { rootMargin: "200px" },
);
document.querySelectorAll(".grid video").forEach((v) => io.observe(v));
