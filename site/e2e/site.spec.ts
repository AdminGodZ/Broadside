import { expect, test } from "./fixtures";

test("the home page shows, and leads to the game", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("Broadside");
  await expect(page.locator("h1")).toBeVisible();
  // The page is never left hidden waiting for its font (Base.astro).
  await expect(page.locator("html")).not.toHaveClass(/fonts-wait/);
  await page.locator('main a[href="/play"]').first().click();
  await expect(page).toHaveURL(/\/play$/);
  await expect(page.locator("#home .layer .hull")).toHaveCount(5);
});

test("the download section offers a build for each system", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#download-main")).toHaveAttribute("href", /github\.com\/.+\/releases/);
  await page.locator("details.systems summary").click();
  await expect(page.locator("details.systems li a")).not.toHaveCount(0);
});

test("an earlier version can be chosen, for every system", async ({ page }) => {
  await page.goto("/");
  const menu = page.locator("details.versions");
  const options = menu.locator("button[data-version]");
  const links = page.locator("details.systems li a");
  const current = await options.first().getAttribute("data-version");
  const earlier = await options.nth(1).getAttribute("data-version");
  expect(earlier).toMatch(/^\d+\.\d+\.\d+$/);
  // Every version carries the day it came out, the newest first.
  const days = await options.locator("time").evaluateAll((all) => all.map((t) => (t as HTMLTimeElement).dateTime));
  expect(days).toHaveLength(await options.count());
  expect(days).toEqual([...days].sort().reverse());
  for (const day of days) expect(day).toMatch(/^\d{4}-\d\d-\d\d$/);
  const [newest, before] = await options.locator("time").allTextContents();
  expect(before).toMatch(/^\d{1,2} [A-Z][a-z]+ \d{4}$/);
  const files = new RegExp(`/releases/download/v${earlier!.replaceAll(".", "\\.")}/broadside-`);

  await menu.locator("summary").click();
  // The list opens below its line, not over it.
  const [line, list] = [await menu.locator("summary").boundingBox(), await menu.locator("ul").boundingBox()];
  expect(list!.y).toBeGreaterThanOrEqual(line!.y + line!.height);
  await options.nth(1).click();
  await expect(menu).not.toHaveAttribute("open");
  await expect(menu.locator("summary")).toHaveText(`Version ${earlier}, ${before}`);
  await expect(links).toHaveCount(5);
  for (const link of await links.all()) await expect(link).toHaveAttribute("href", files);
  await expect(page.locator("#download-main")).toHaveAttribute("href", new RegExp(`/releases/(download|tag)/v${earlier}`));
  await expect(page.locator("#version-game a")).toHaveAttribute("href", new RegExp(`/download/v${earlier}/broadside\\.html$`));
  // How to check a download shows only for versions whose files are signed (from 0.4.1 on).
  const proof = page.locator("#version-proof");
  for (const option of await options.all()) {
    const signed = (await option.getAttribute("data-proven")) === "true";
    expect(signed).toBe(!["0.1.0", "0.2.0", "0.3.0", "0.4.0"].includes((await option.getAttribute("data-version"))!));
    await menu.locator("summary").click();
    await option.click();
    await expect(proof).toBeVisible({ visible: signed });
  }
  await expect(proof).toContainText("gh attestation verify FILE --repo AdminGodZ/Broadside");

  await menu.locator("summary").click();
  await options.nth(0).click();
  await expect(menu.locator("summary")).toHaveText(`Version ${current}, ${newest}`);
  for (const link of await links.all()) {
    const file = await link.getAttribute("data-file");
    await expect(link).toHaveAttribute("href", `https://github.com/AdminGodZ/Broadside/releases/download/v${current}/${file}`);
  }
  await expect(page.locator("#version-game")).toBeHidden();
});

for (const path of ["/", "/play"]) {
  test(`${path} fits a phone's width`, async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 });
    await page.goto(path);
    const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(await overflow()).toBeLessThanOrEqual(0);
    // The menus lie over the page, but a wide one would still widen it. By keyboard: after a
    // jump down the page, sections laid out late can move a line away from under a click.
    for (const menu of await page.locator("#download details").all()) {
      await menu.locator("summary").press("Enter");
      await expect(menu.locator("ul")).toBeVisible();
      expect(await overflow()).toBeLessThanOrEqual(0);
      await menu.locator("summary").press("Escape");
      await expect(menu.locator("ul")).toBeHidden();
    }
  });
}

test("the replay appends new shots and pauses away from the board", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/");
  const shots = page.locator("#board .shots > :not(.latest)");
  const first = await shots.first().elementHandle();
  await expect.poll(() => shots.count()).toBeGreaterThan(1);
  expect(await first.evaluate((n) => n.isConnected)).toBe(true);
  await page.evaluate(() => window.scrollTo({ top: document.body.scrollHeight, behavior: "instant" }));
  await expect(page.locator("#board")).not.toBeInViewport();
  await page.waitForTimeout(100);
  const count = await shots.count();
  await page.waitForTimeout(550);
  expect(await shots.count()).toBe(count);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
  await expect.poll(() => shots.count()).toBeGreaterThan(count);
});
