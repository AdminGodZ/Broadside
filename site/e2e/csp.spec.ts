import { get } from "node:http";
import { expect, test } from "./fixtures";

// The Content-Security-Policy: each page's own, written into it by scripts/csp.mjs, and the
// header vercel.json adds. That it lets the site's own scripts, styles and engine through is
// what every other test shows: a browser logs what it turns away, and a logged error fails a test.
for (const path of ["/", "/play", "/broadside"]) {
  test(`${path} turns away a script that isn't the site's`, async ({ page, errors }) => {
    const response = await page.goto(path);
    expect(response!.headers()["content-security-policy"]).toContain("frame-ancestors 'none'");
    const policy = await page.locator('meta[http-equiv="content-security-policy"]').getAttribute("content");
    // The offline file names no place to load anything from, not even its own folder.
    if (path === "/broadside") expect(policy).not.toContain("'self'");
    expect(policy).toMatch(path === "/broadside" ? /^default-src 'none'; script-src 'wasm-unsafe-eval' 'sha256-/ : /^default-src 'none'; script-src 'self' 'wasm-unsafe-eval' 'sha256-/);

    const refused = await page.evaluate(
      () =>
        new Promise<string>((done) => {
          document.addEventListener("securitypolicyviolation", (e) => done(e.violatedDirective), { once: true });
          const script = document.createElement("script");
          script.textContent = "window.injected = true";
          document.head.append(script);
          setTimeout(() => done("nothing was refused"), 2000);
        }),
    );
    expect(refused).toMatch(/^script-src/);
    expect(await page.evaluate(() => "injected" in window)).toBe(false);
    errors.length = 0; // the browser logs the refusal
  });
}

test("every address carries the protective headers", async ({ request }) => {
  for (const path of ["/", "/play", "/broadside", "/.well-known/security.txt"]) {
    const headers = (await request.get(path)).headers();
    expect(headers, path).toMatchObject({
      "x-content-type-options": "nosniff",
      "x-frame-options": "DENY",
      "strict-transport-security": "max-age=63072000; includeSubDomains",
      "cross-origin-opener-policy": "same-origin", // a page that opens the game can't steer its tab afterwards
      "cross-origin-resource-policy": "same-origin",
      "permissions-policy": expect.stringContaining("camera=()"),
    });
  }
});

test("security.txt says where to report a problem, and is still valid", async ({ request }) => {
  const response = await request.get("/.well-known/security.txt");
  expect(response.headers()["content-type"]).toMatch(/^text\/plain/);
  const text = await response.text();
  expect(text).toMatch(/^Contact: https:\/\/github\.com\/AdminGodZ\/Broadside\/security\/advisories\/new$/m);
  expect(text).toMatch(/^Canonical: https:\/\/broadside\.admingod\.ch\/\.well-known\/security\.txt$/m);
  const expires = Date.parse(/^Expires: (.+)$/m.exec(text)![1]);
  expect(expires).toBeGreaterThan(Date.now());
});

test("the test server stays inside dist/ and survives a broken address", async ({ baseURL }) => {
  const status = (path: string) =>
    new Promise<number>((done, fail) => {
      const { hostname, port } = new URL(baseURL!);
      get({ hostname, port, path }, (response) => { response.resume(); done(response.statusCode!); }).on("error", fail);
    });
  expect(await status("/..%2fdist-other/file")).toBe(403);
  expect(await status("/..%2f..%2fvercel.json")).toBe(403);
  expect(await status("/%")).toBe(400);
  expect(await status("/")).toBe(200);
});
