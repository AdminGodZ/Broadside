import { expect, playOut, saveFleet, test } from "./fixtures";

const OVER = /^(Victory in \d+ shots|The engine wins in \d+ shots)$/;

test.beforeEach(async ({ page }) => saveFleet(page));

test("a whole game: started before the engine is in, played out, then another", async ({ page }) => {
  await page.goto("/play", { waitUntil: "commit" });
  // Start battle as soon as it shows: it waits for the engine, which loads in parallel.
  await page.locator("#start").click();
  await expect(page.locator("#target-col")).toBeVisible();
  await expect(page.locator("#log li").last()).toHaveText(/^Coin toss: /);

  const game = await playOut(page);
  expect(game.over).toBe(true);
  expect(game.heading).toMatch(OVER);
  // The engine's fleet is shown once it's over, sunk or outlined.
  await expect(page.locator("#target .layer .hull")).toHaveCount(5);
  const record = Number(await page.locator("#rec-w").textContent()) + Number(await page.locator("#rec-l").textContent());
  expect(record).toBe(1);
  await expect(page.locator("#resign")).toBeHidden();

  await page.locator("#new-game").click();
  await expect(page.locator("#dock")).toBeVisible();
  await expect(page.locator("#banner")).toBeHidden();
  await expect(page.locator("#log li")).toHaveCount(0);
  await expect(page.locator("#msg .msg-sub")).toHaveText(/^Your last fleet is in position\./);
  await page.locator("#start").click();
  await expect(page.locator("#target-col")).toBeVisible();
  expect((await playOut(page, 3)).engineShots).toBe(3);
});

test("Start battle pressed before the game's script is in still starts it", async ({ page }) => {
  // The script held back until the test lets it go (a slow connection): the page has drawn the
  // fleet and enabled Start on its own (Game.astro), so a press then must not be lost.
  let release!: () => void;
  const held = new Promise<void>((done) => (release = done));
  await page.route(/\/_astro\/Game\.astro.*\.js$/, async (route) => {
    await held;
    await route.continue();
  });
  await page.goto("/play", { waitUntil: "commit" });
  await expect(page.locator("#start")).toBeEnabled();
  await page.locator("#start").click();
  await expect(page.locator("#start")).toHaveAttribute("data-pressed", "1"); // noted by the page's own script
  await expect(page.locator("#msg")).toContainText("Starting battle");
  await expect(page.locator("#start")).toBeDisabled();
  release();
  await expect(page.locator("#target-col")).toBeVisible();
  await expect(page.locator("#log li").last()).toHaveText(/^Coin toss: /);
});

test("a worker starts the battle before window.load with slow assets", async ({ page }) => {
  const downloads: string[] = [];
  page.on("request", (req) => { if (req.url().endsWith(".wasm")) downloads.push(req.url()); });
  // A successful game here must be using the worker, even with a slow font.
  await page.addInitScript(() => {
    WebAssembly.instantiate = () => { throw new Error("compiled on the page"); };
    // WebKit can finish font selection using the fallback while the optional
    // font request is held. An eager image keeps window.load pending everywhere.
    document.addEventListener("DOMContentLoaded", () => {
      const image = new Image();
      image.hidden = true;
      image.src = document.querySelector<HTMLLinkElement>('link[rel="icon"]')!.href + "?slow";
      document.body.append(image);
    });
  });
  let release!: () => void;
  const held = new Promise<void>((done) => (release = done));
  await page.route(/\.woff2$|\.svg\?slow$/, async (route) => {
    await held;
    await route.continue();
  });
  try {
    await page.goto("/play", { waitUntil: "domcontentloaded" });
    await page.locator("#start").click();
    await expect(page.locator("#target.ready")).toBeVisible();
    expect(await page.evaluate(() => document.readyState)).toBe("interactive");
    expect(downloads).toHaveLength(1);
  } finally {
    release();
    await page.waitForLoadState("load");
  }
});

test("the heat map shows where the engine expects your ships, and follows its shots", async ({ page }) => {
  await page.goto("/play");
  await page.locator("#start").click();
  await page.locator("#heat").check();
  await expect(page.locator("#heat-scale")).toBeVisible();
  await expect(page.locator("#home .cell .heat").first()).toBeAttached();
  const shades = await page.locator("#home .heat").elementHandles();
  await playOut(page, 5);
  await expect(page.locator("#target .cell.fresh")).toHaveCount(1);
  // All still-unshot cells retain their original overlay nodes.
  expect(await page.evaluate((nodes) => nodes.filter((n) => n.isConnected).length, shades)).toBe(95);
  // Every cell the engine hasn't fired at carries its chance; the five it has, none.
  await expect(page.locator("#home .cell .heat")).toHaveCount(95);
  await expect(page.locator("#home .cell .pct").first()).toHaveText(/^[A-J]\d{1,2}: (\d+%|under 1%|over 99%)$/);
  await page.locator("#heat").uncheck();
  await expect(page.locator("#home .cell .heat")).toHaveCount(0);
});

test("resigning while the engine aims: its shot never lands", async ({ page }) => {
  await page.goto("/play");
  await page.locator("#start").click();
  await expect(page.locator("#target-col")).toBeVisible();
  // In the page, so the resign comes inside the engine's 0.12 s.
  const aiming = await page.evaluate(async () => {
    const sleep = (ms: number) => new Promise((done) => setTimeout(done, ms));
    let open: HTMLButtonElement | null;
    while (!(open = document.querySelector("#target.ready .cell.open"))) await sleep(5);
    open.click();
    while (!document.getElementById("msg")!.textContent!.includes("aiming")) await sleep(1);
    document.getElementById("resign")!.click();
    return true;
  });
  expect(aiming).toBe(true);
  await expect(page.locator("#banner h3")).toHaveText(/^The engine wins in \d+ shots$/);
  await expect(page.locator("#target .reveal")).toHaveCount(5);
  await page.locator("#new-game").click();
  await page.waitForTimeout(600); // past when the engine's shot would have landed
  await expect(page.locator("#log li")).toHaveCount(0);
  await expect(page.locator("#home .cell.hit, #home .cell.miss")).toHaveCount(0);
  await expect(page.locator("#dock")).toBeVisible();
});

test("without a worker, the engine runs on the page", async ({ page }) => {
  await page.addInitScript(() => {
    (window as { Worker?: unknown }).Worker = undefined;
  });
  await page.goto("/play");
  await page.locator("#start").click();
  const game = await playOut(page);
  expect(game.heading).toMatch(OVER);
  await expect(page.locator("#target .layer .hull")).toHaveCount(5);
});

test("winning: the banner and the record say so", async ({ page }) => {
  // The test can't outplay the engine, so on the page's thread (no worker) the engine is told the
  // player has won after three shots.
  await page.addInitScript(() => {
    (window as { Worker?: unknown }).Worker = undefined;
    const instantiate = WebAssembly.instantiate.bind(WebAssembly) as (...a: unknown[]) => Promise<WebAssembly.Instance>;
    let shots = 0;
    (WebAssembly as { instantiate: unknown }).instantiate = async (...args: unknown[]) => {
      const instance = await instantiate(...args);
      const real = instance.exports as Record<string, (...a: number[]) => number>;
      const exports = { ...real, bs_player_fire: (c: number) => (shots++, real.bs_player_fire(c)), bs_player_won: () => (shots >= 3 ? 1 : 0) };
      return { exports } as unknown as WebAssembly.Instance;
    };
  });
  await page.goto("/play");
  await page.locator("#start").click();
  const game = await playOut(page);
  expect(game.heading).toBe("Victory in 3 shots");
  await expect(page.locator("#rec-w")).toHaveText("1");
  await expect(page.locator("#rec-avg")).toHaveText("3.0");
});

// During a release a browser can ask for a file the server doesn't have yet, and would then keep
// that "not found" for a year. The page asks the server again.
for (const [what, file] of [["engine", /\.wasm$/], ["game's script", /\/_astro\/Game\.astro.*\.js$/]] as const) {
  test(`the ${what} missing at first is asked for again`, async ({ page, errors }) => {
    let missed = false;
    // The script is asked for by its preload too: both get the first answer, until the page asks past the cache.
    await page.route(file, (route) => {
      if (route.request().resourceType() === "fetch" && (missed || what !== "engine")) return route.continue();
      missed = true;
      return route.fulfill({ status: 404, contentType: "text/plain", body: "not found" });
    });
    await page.goto("/play");
    await page.locator("#start").click();
    await expect(page.locator("#target-col")).toBeVisible();
    expect((await playOut(page, 2)).engineShots).toBe(2);
    expect(missed).toBe(true);
    expect(errors.every((e) => /fail|load|MIME|module/i.test(e)), errors.join("\n")).toBe(true); // the miss itself, logged by the browser
    errors.length = 0;
  });
}

test("an engine that can't load says so", async ({ page, errors }) => {
  await page.route(/\.wasm$/, (route) => route.abort());
  await page.goto("/play");
  await expect(page.locator(".error")).toHaveText(/^The engine could not start: /);
  // The failed request is the only error, and it's expected here.
  expect(errors.every((e) => /fail|wasm|network|load/i.test(e))).toBe(true);
  errors.length = 0;
});
