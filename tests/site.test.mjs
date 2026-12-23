import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import { createHash } from "node:crypto";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = path => readFile(new URL(path, root), "utf8");
const manifest = JSON.parse(await read("site-manifest.json"));
const routeFile = route => route === "/" ? "index.html" : route.replace(/^\/+|\/+$/g, "") + "/index.html";
const pages = new Map(await Promise.all(manifest.routes.map(async route => [route, await read(routeFile(route))])));

test("all eleven current pages are exported from one reviewed revision", () => {
  assert.equal(pages.size, 11);
  assert.match(manifest.sourceRevision, /^[a-f0-9]{40}$/);
  for (const [route, html] of pages) {
    assert.match(html, /Generated from claire-wang-portfolio/, route);
    assert.match(html, /Xinzhu(?: Claire| “Claire”)? Wang/, route);
    assert.doesNotMatch(html, /file:\/\/|\/Users\/|localhost:|katex-error|chatgpt\.site|Private manuscript preview/, route);
    assert.match(html, /<script[^>]+type="module"/, route);
  }
});

test("every exported file matches the synchronized bundle", async () => {
  for (const [file, expected] of Object.entries(manifest.files)) {
    const actual = createHash("sha256").update(await readFile(new URL(file, root))).digest("hex");
    assert.equal(actual, expected, file);
  }
  await access(new URL(".nojekyll", root));
});

test("search engines receive canonical identity and discovery files", async () => {
  const origin = "https://clairexinzhuwang.github.io";
  for (const [route, html] of pages) {
    // /health only points to the Research page, where its former content now lives.
    const canonical = origin + (route === "/" ? "" : route === "/health" ? "/research/" : route + "/");
    assert.ok(html.includes('<link rel="canonical" href="' + canonical + '"/>'), route);
    assert.match(html, /<meta name="robots" content="index, follow"\/>/, route);
  }

  const home = pages.get("/");
  const jsonLdMatch = home.match(/<script type="application\/ld\+json">([^<]+)<\/script>/);
  assert.ok(jsonLdMatch);
  const person = JSON.parse(jsonLdMatch[1]);
  assert.equal(person["@type"], "Person");
  assert.equal(person["@id"], origin + "/#person");
  assert.equal(person.name, "Xinzhu Claire Wang");
  assert.ok(person.sameAs.includes("https://github.com/clairexinzhuwang"));
  const dosePaper = person.subjectOf.find(item => item.name.includes("Bayesian Optimization for Dose Finding"));
  assert.ok(dosePaper);
  assert.ok(dosePaper.identifier.some(item => item.propertyID === "DOI" && item.value === "10.48550/arXiv.2610.09245"));
  assert.ok(dosePaper.identifier.some(item => item.propertyID === "arXiv" && item.value === "2610.09245"));
  assert.ok(dosePaper.sameAs.includes("https://doi.org/10.48550/arXiv.2610.09245"));

  const robots = await read("robots.txt");
  assert.match(robots, /User-agent: \*/);
  assert.match(robots, /Sitemap: https:\/\/clairexinzhuwang\.github\.io\/sitemap\.xml/);

  const verification = await read("googlec1172d0f4f61b72c.html");
  assert.equal(verification.trim(), "google-site-verification: googlec1172d0f4f61b72c.html");

  const sitemap = await read("sitemap.xml");
  const listed = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map(match => match[1]).sort();
  const expected = manifest.routes.filter(route => route !== "/health").map(route => origin + (route === "/" ? "/" : route + "/")).sort();
  assert.deepEqual(listed, expected);
  assert.match(sitemap, /research\/bayesian-dose-finding\/<\/loc><lastmod>2026-12-22<\/lastmod>/);
});

test("local navigation, anchors, scripts and styles resolve on static hosting", async () => {
  for (const [route, html] of pages) {
    for (const match of html.matchAll(/<(?:a|link|script|img)\b[^>]*?\b(?:href|src)="([^"]+)"/g)) {
      const value = match[1].replaceAll("&amp;", "&");
      const url = new URL(value, manifest.origin + route);
      if (url.origin !== manifest.origin) continue;
      const targetRoute = url.pathname.replace(/\/$/, "") || "/";
      const target = pages.get(targetRoute);
      if (target !== undefined) {
        if (url.hash) assert.ok(target.includes('id="' + decodeURIComponent(url.hash.slice(1)) + '"'), `${route}: ${value}`);
      } else {
        await access(new URL(url.pathname.slice(1), root)).catch(() => assert.fail(`${route}: missing ${value}`));
      }
    }
  }
  for (const file of Object.keys(manifest.files).filter(file => file.endsWith(".css"))) {
    for (const match of (await read(file)).matchAll(/url\(["']?([^\s)'"?]+)(?:\?[^)'"\s]*)?["']?\)/g)) {
      if (/^(data:|https?:)/.test(match[1])) continue;
      const url = match[1].startsWith("/") ? new URL(match[1].slice(1), root) : new URL(match[1], new URL(file, root));
      await access(url);
    }
  }
});

test("homepage includes the current work and removes retired content", () => {
  const html = pages.get("/");
  for (const text of ["Thesis work", "Bayesian optimization", "Clinical research", "Seeking full-time roles beginning June 2027",
    "Inference for optimization of U-processes using stochastic gradient descent", "High-dimensional inference with general U-statistic scores without outcome sparsity",
    "Safe multi-objective optimization with a declared model family",
    "Bayesian Optimization with Safety Rules for Two-Drug Dose Finding", "Emory COVID-19 Health Equity Dashboard", "MSPH thesis"])
    assert.ok(html.includes(text), text);
  assert.ok(html.indexOf("Inference for optimization of U-processes") < html.indexOf("High-dimensional inference with general U-statistic scores without outcome sparsity"));
  assert.match(html, /<a href="\/research\/high-dimensional-inference#false-positives"[^>]*><img src="\/research\/previews\/highdim-principle\.svg"/);
  assert.doesNotMatch(html, /research\/previews\/highdim-results\.svg|High-Dimensional Pairwise U-Statistic M-Estimation/);
  assert.doesNotMatch(html, /Randomized Campaign Analysis|replay-corrected|email-campaign-experiment/);
  for (const page of pages.values()) assert.doesNotMatch(page, /AAAI/);
});

test("high-dimensional research publishes three results with figures and scope, without private methods", async () => {
  const html = pages.get("/research/high-dimensional-inference");
  const text = html.replace(/<!--[\s\S]*?-->/g, '');
  assert.ok(html.includes("<h1>High-dimensional inference with general U-statistic scores without outcome sparsity</h1>"));
  assert.match(html, /class="[^"]*highdim-page/);
  assert.match(html, /data-reviewed-research-summary="true"/);
  assert.match(html, /rank regression and win ratios/);
  assert.equal((html.match(/<ol class="highdim-points">[\s\S]*?<\/ol>/)?.[0].match(/<li\b/g) ?? []).length, 3);
  for (const [section, file, width, height] of [
    ['false-positives', 'highdim-false-positives.svg', 700, 300], ['power', 'highdim-power.svg', 700, 352],
    ['real-data', 'highdim-kras.svg', 700, 424], ['real-data', 'highdim-real-data.svg', 640, 302]]) {
    const block = html.match(new RegExp('<section\\b[^>]*id="' + section + '"[^>]*>[\\s\\S]*?<\\/section>'))?.[0];
    assert.ok(block, section);
    const src = '/research/' + file;
    const link = block.match(new RegExp('<a\\b[^>]*href="' + src.replaceAll('.', '\\.') + '"[^>]*>[\\s\\S]*?<\\/a>'))?.[0];
    assert.ok(link, file);
    assert.match(link, /target="_blank"/);
    const image = link.match(/<img\b[^>]*>/)?.[0];
    assert.ok(image?.includes('src="' + src + '"') && image.includes('width="' + width + '"') && image.includes('height="' + height + '"'), file);
    assert.match(image, /alt="[^"]{80,}"/);
    const svg = await read(src.slice(1));
    assert.match(svg, new RegExp('viewBox="0 0 ' + width + ' ' + height + '"'));
    assert.match(svg, /<desc id="desc">[^<]{80,}<\/desc>/);
  }
  assert.match(await read('research/highdim-kras.svg'), /prefers-reduced-motion/);
  const scope = html.match(/<section\b[^>]*id="scope"[^>]*>[\s\S]*?<\/section>/)?.[0];
  assert.ok(scope);
  assert.match(scope, /chosen after exploratory trials/);
  assert.match(scope, /asymptotic/);
  assert.match(scope, /this one included/);
  const details = scope.match(/<details\b[^>]*>[\s\S]*?<\/details>/)?.[0];
  assert.ok(details);
  assert.doesNotMatch(details, /^<details\b[^>]*\bopen(?:[\s=>])/);
  assert.match(details, /authors’ code and settings where available/);
  assert.match(details, /Not every design meets each test’s conditions/);
  assert.match(text, /Without confounding/);
  assert.doesNotMatch(text, /keeps? (?:its|the) (?:nominal )?level|\binvalid\b|\bvalid test|lack of a sparse|dense outcome model/i);
  assert.doesNotMatch(html, /<math\b|class="katex"|<select\b|<input\b|<canvas\b|<svg\b|id="walkthrough"/);
  assert.doesNotMatch(html, /tail-averaged SGD|adaptive-cap|known.count reference|High-dimensional inference walkthrough|X-only|learned subspace|three-vector|four-vector|Hessian adjustment|Hessian-based direction|nodewise|FISTA|coordinate descent|overlap.based|Bonferroni|Gaussian Monte Carlo draws approximate|orthogonali[sz]|cross-fit|Hoeffding|lasso|penali[sz]ed|selected regression|degenerate/i);
  for (const route of ['/', '/research', '/code']) {
    assert.doesNotMatch(pages.get(route), /High-Dimensional Pairwise U-Statistic M-Estimation|Support Recovery and Post-Recovery|99\.99%|Joint success ·|high-dimensional-inference#walkthrough|research\/previews\/highdim-results\.svg|highdim-joint-coverage/);
  }
  const forbidden = /High-Dimensional Pairwise U-Statistic M-Estimation|tail-averaged SGD|adaptive-cap|candidate_contains|cov_sandwich|cov_pooled|X-only|learned subspace|three-vector|four-vector|Hessian adjustment|Hessian-based direction|nodewise|FISTA|coordinate descent|Ustat_Professor_|FINAL_RESULTS_2026-10-30/i;
  for (const file of Object.keys(manifest.files)) {
    assert.doesNotMatch(file, /highdim-results\.svg|highdim-joint-coverage|pairwise-preview|highdim-preview-data|highdim-workbench|stock-signal|Ustat_Professor_|SOURCE_MAP|source\/equations/);
    if (/\.(?:html|js|json|svg|css|txt|xml)$/.test(file)) assert.doesNotMatch(await read(file), forbidden, file);
  }
});

test("clinical research appears once, on the research page; /health only points there", () => {
  const health = pages.get("/health");
  assert.match(health, /href="\/research#clinical-research"/);
  assert.match(health, /<link rel="canonical" href="https:\/\/clairexinzhuwang\.github\.io\/research\/"\/>/);
  assert.doesNotMatch(health, /mariposa-context|HFMSE and RULM|proposed secondary causal analysis/);
  for (const [route, html] of pages) {
    const header = html.match(/<header class="site-header">[\s\S]*?<\/header>/)?.[0] ?? '';
    assert.doesNotMatch(header, /href="\/health"/, route);
  }
});

test("research pages preserve results, interactive controls and release boundaries", () => {
  const safe = pages.get("/research/safe-multi-objective-optimization");
  assert.ok(safe, "safe MOBO page exported");
  for (const text of ["Manuscript in preparation", "The Price of Safety in Multi-Objective Optimization", "advisor approval",
    "Safe with high probability", "No multiplier to tune", "Any search rule", "The principle", "Premise", "Admission",
    "Guarantee", "Figure · Williams–Otto reactor (Williams and Otto, 1960)"]) assert.ok(safe.includes(text), text);
  assert.doesNotMatch(safe, /What is not claimed|\btoy\b|preregist|not results of the study/i);
  for (const html of pages.values()) assert.doesNotMatch(html, /certified hypervolume|Two Costs of Certifying|narrow-access benchmark/i);
  const low = pages.get("/research/computation-aware-inference");
  for (const text of ["<h1>Inference for optimization of U-processes using stochastic gradient descent</h1>", "advisor approval", "We develop such inference from stochastic gradient descent", "ustat-animation.svg"])
    assert.ok(low.includes(text), text);
  assert.doesNotMatch(low, /V64|V51|v64-figure1|Insurance claim severity|Thirty-day readmission|58\.8%|earlier proposal benchmark|id="walkthrough"|class="katex"|class="figure-fullsize"/);
  for (const route of ["/", "/research", "/code", "/research/computation-aware-inference"]) assert.doesNotMatch(pages.get(route), /inverse.Hessian|log₂|136 seconds|20\.3 hours|nine days|Wald interval|limit distribution/, route);
  const lowSummary = low.match(/<p\b[^>]*data-research-summary="low-dimensional"[^>]*>([\s\S]*?)<\/p>/)?.[1];
  assert.equal(lowSummary, "Rank regression, bipartite ranking and metric learning minimize the average of a loss over all pairs or triplets of observations, which can be too slow to compute for large datasets. Stochastic gradient descent samples pairs or triplets instead. This reduces the cost, but the estimate then varies with both the data and the sampled pairs or triplets, and when the computing budget is too small for the second source to be negligible, valid inference must account for both sources. We develop such inference from stochastic gradient descent.");
  for (const route of ["/", "/research", "/code"]) assert.doesNotMatch(pages.get(route), /v64-figure1|58\.8%|#walkthrough|#budget-results/, route);
  const sma = pages.get("/research/sma-treatment-comparisons");
  for (const phrase of ['Hammersmith Functional Motor Scale–Expanded', 'Revised Upper Limb Module',
    'Methods overview', 'Causal challenges in SMA', 'Causal interpretation',
    'Results, cohort details and study materials are withheld']) assert.ok(sma.includes(phrase),phrase);
  assert.doesNotMatch(sma, /sma-results-figure|sma-forest|sma-analytic-figure|Technical specification|baseline patients|bootstrap fits|zero random-intercept variance|R25|R26/);
  assert.ok(!Object.keys(manifest.files).some(file => /sma-comparison|sma-study-explorer|sma-treatment-window|sma-summary-results/.test(file)));
  for (const route of [
    "/research/computation-aware-inference",
    "/research/high-dimensional-inference",
    "/research/safe-multi-objective-optimization",
    "/research/sma-treatment-comparisons",
  ]) {
    const html = pages.get(route);
    assert.match(html, route === "/research/sma-treatment-comparisons"
      ? /Results, cohort details and study materials are withheld/
      : /advisor approval/, route);
    assert.doesNotMatch(html, /href="\/[^\"]*\.(?:pdf|docx|tex|zip)"|arxiv\.org/, route);
  }

  for (const route of ["/", "/research", "/research/bayesian-dose-finding"]) {
    assert.match(pages.get(route), /href="https:\/\/doi\.org\/10\.48550\/arXiv\.2610\.09245"/, route);
    assert.match(pages.get(route), /href="https:\/\/arxiv\.org\/abs\/2610\.09245"/, route);
    assert.match(pages.get(route), /href="https:\/\/github\.com\/clairexinzhuwang\/dose-combination-bo"/, route);
  }
  const dose = pages.get("/research/bayesian-dose-finding");
  assert.match(dose, /<meta name="citation_doi" content="10\.48550\/arXiv\.2610\.09245"\/>/);
  assert.match(dose, /href="https:\/\/arxiv\.org\/pdf\/2610\.09245"/);
  assert.match(dose, /"@type":"ScholarlyArticle"/);
  assert.match(dose, /"propertyID":"DOI","value":"10\.48550\/arXiv\.2610\.09245"/);
  assert.match(dose, /"propertyID":"arXiv","value":"2610\.09245"/);
  assert.match(dose, /"codeRepository":"https:\/\/github\.com\/clairexinzhuwang\/dose-combination-bo"/);
  assert.doesNotMatch(dose, /Unpublished manuscript|data-private-research-preview="true"/i);
  assert.match(pages.get("/code"), /dose-combination-bo/);
});

test("dose-finding pages show the safety-rules revision", async () => {
  const dose = pages.get("/research/bayesian-dose-finding");
  assert.match(dose, /<h1>Bayesian Optimization with Safety Rules for Two-Drug Dose Finding<\/h1>/);
  assert.match(dose, /Revised preprint in preparation/);
  assert.match(dose, /<meta name="citation_title" content="Bayesian Optimization for Dose Finding with Two Agents: Participant Allocation and Final Selection"\/>/);
  assert.doesNotMatch(dose, /class="visual-figure"|dose-matched-safety/);
  await assert.rejects(read("research/dose-matched-safety.svg"));
  for (const heading of ["A continuous efficacy outcome helped Comb-BOIN12 find the target", "With the safety rules fixed, the score sets where participants are treated",
    "On the five surfaces, more correct selection came with more selection or exposure above the limit", "Counting later patients raises correct selection, with more participants above the limit"])
    assert.ok(dose.includes(`<h3>${heading}</h3>`), heading);
  for (const route of ["/", "/research", "/research/bayesian-dose-finding"]) {
    assert.ok(pages.get(route).includes("Bayesian Optimization with Safety Rules for Two-Drug Dose Finding"), route);
    assert.doesNotMatch(pages.get(route), /Matched Safety|five situations|equal safety|too-toxic recommendation|7\.46 events\/hour|knowledge-gradient evaluator|tMSE was ahead of both/, route);
    if (route === "/research/bayesian-dose-finding") assert.match(pages.get(route), /Comb-BOIN12/, route);
    assert.match(pages.get(route), /online constrained knowledge gradient/, route);
  }
});

test("public bundle excludes source, unpublished documents and obsolete assets", async () => {
  async function walk(directory, prefix = "") {
    const paths = [];
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      if (entry.name === ".git") continue;
      const path = prefix + entry.name;
      if (entry.isDirectory()) paths.push(...await walk(new URL(entry.name + "/", directory), path + "/"));
      else paths.push(path);
    }
    return paths;
  }
  const paths = await walk(root);
  assert.deepEqual(paths.filter(path => /\.(?:pdf|docx?|tex|zip|parquet|csv|map)$/i.test(path)), ["research/SIP2026_Wang_Love.pdf"]);
  assert.equal(createHash("sha256").update(await readFile(new URL("research/SIP2026_Wang_Love.pdf", root))).digest("hex"), "053115403e2915581a894365b68221452b745f9bfab71f9e4ee853ea38475436");
  assert.deepEqual(paths.filter(path => /^(?:app|dist|\.openai|node_modules|projects|artifacts|data|downloads|research-code)\//.test(path)), []);
  assert.ok(!paths.some(path => /sip-2026-poster|email-campaign|email-experiment/.test(path)));
});
