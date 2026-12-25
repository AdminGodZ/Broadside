import { copyFileSync, mkdirSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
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

test("the offline file runs no script but its own", async ({ page, errors, browserName }, info) => {
  test.skip(browserName === "firefox", "Firefox applies no page's policy to file: addresses (SubjectToCSP in nsCSPService.cpp)");
  const folder = info.outputPath("downloads");
  mkdirSync(folder, { recursive: true });
  copyFileSync(fileURLToPath(FILE), join(folder, "broadside.html"));
  writeFileSync(join(folder, "other.js"), "window.other = true");
  await page.goto(pathToFileURL(join(folder, "broadside.html")).href);
  const loaded = await page.evaluate(
    () =>
      new Promise((done) => {
        const script = document.createElement("script");
        script.src = "other.js";
        script.onload = () => done("loaded");
        script.onerror = () => done("refused");
        document.head.append(script);
      }),
  );
  expect(loaded).toBe("refused");
  expect(await page.evaluate(() => "other" in window)).toBe(false);
  errors.length = 0; // the browser logs the refusal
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
