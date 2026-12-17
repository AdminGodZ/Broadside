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
  const files = new RegExp(`/releases/download/v${earlier!.replaceAll(".", "\\.")}/broadside-`);

  await menu.locator("summary").click();
  // The list opens below its line, not over it.
  const [line, list] = [await menu.locator("summary").boundingBox(), await menu.locator("ul").boundingBox()];
  expect(list!.y).toBeGreaterThanOrEqual(line!.y + line!.height);
  await options.nth(1).click();
  await expect(menu).not.toHaveAttribute("open");
  await expect(menu.locator("summary")).toHaveText(`Version ${earlier}`);
  await expect(links).toHaveCount(5);
  for (const link of await links.all()) await expect(link).toHaveAttribute("href", files);
  await expect(page.locator("#download-main")).toHaveAttribute("href", new RegExp(`/releases/(download|tag)/v${earlier}`));
  await expect(page.locator("#version-game a")).toHaveAttribute("href", new RegExp(`/download/v${earlier}/broadside\\.html$`));

  await menu.locator("summary").click();
  await options.nth(0).click();
  await expect(menu.locator("summary")).toHaveText(`Version ${current}`);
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
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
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
