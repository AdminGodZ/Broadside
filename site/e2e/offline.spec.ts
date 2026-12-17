import { pathToFileURL } from "node:url";
import { join } from "node:path";
import { expect, playOut, test } from "./fixtures";

// dist/broadside.html: the game in one file (scripts/offline.mjs), opened from disk.
const FILE = pathToFileURL(join(import.meta.dirname, "..", "dist", "broadside.html")).href;

test("the offline file plays from disk", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (req) => { if (/^https?:/.test(req.url())) requests.push(req.url()); });
  await page.addInitScript(() => {
    WebAssembly.instantiate = () => { throw new Error("offline worker failed to start"); };
  });
  await page.goto(FILE);
  await expect(page.locator("#home .layer .hull")).toHaveCount(5);
  await page.locator("#start").click();
  await expect(page.locator("#target-col")).toBeVisible();
  expect((await playOut(page, 8)).engineShots).toBe(8);
  expect(requests).toEqual([]);
  // Its links go back to the site.
  await expect(page.locator('a[href^="/"]')).toHaveCount(0);
});

test("offline fallback works without a worker or native base64 decoding", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, "Worker", { value: undefined });
    Object.defineProperty(Uint8Array, "fromBase64", { value: undefined });
    Object.defineProperty(WebAssembly, "compileStreaming", { value: undefined });
  });
  await page.goto(FILE);
  await page.locator("#start").click();
  await expect(page.locator("#target.ready")).toBeVisible();
});
