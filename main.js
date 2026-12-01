const demos = [["100m","100M Dash"],["400m","400M Dash"],["100m_hurdles","100M Hurdles"],["backpedal","Backpedal"],["tight_hamstrings","100M Dash (with tight hamstrings)"],["carioca","Carioca"],["hop","One-Legged Hop"],["long_jump","Long Jump"],["high_jump","High Jump"]];
document.getElementById("grid").innerHTML = demos.map(([f, n]) =>
  `<figure><video muted loop playsinline preload="metadata" src="assets/demos/${f}.mp4?v=2"></video><figcaption>${n}</figcaption></figure>`).join("");
const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause()), { rootMargin: "200px" });
document.querySelectorAll(".grid video").forEach(v => io.observe(v));
