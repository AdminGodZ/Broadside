import { readFileSync } from "node:fs";
import { join } from "node:path";

// The engine's version, read from the workspace Cargo.toml at build time, so the
// site always names the version it was built from.
const cargo = readFileSync(join(process.cwd(), "..", "Cargo.toml"), "utf8");
const version = /^version\s*=\s*"([^"]+)"/m.exec(cargo)?.[1];
if (!version) throw new Error("no version in ../Cargo.toml");
export const VERSION = version;

export const REPO = "https://github.com/AdminGodZ/Broadside";
export const RELEASES = `${REPO}/releases`;

/** The day each release came out, newest first. The download section offers all of them. When
 * releasing, add the new version. */
const RELEASED: Record<string, string> = {
  "0.4.1": "2026-12-25",
  "0.4.0": "2026-12-25",
  "0.3.0": "2026-12-13",
  "0.2.0": "2026-11-29",
  "0.1.0": "2026-11-20",
};
if (!RELEASED[VERSION]) throw new Error(`no release date for ${VERSION} in src/lib/site.ts`);
/** The releases from before their files were attested (release.yml): nothing proves where these were built. */
const UNPROVEN = new Set(["0.1.0", "0.2.0", "0.3.0", "0.4.0"]);
const written = new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" });
/** Every version on offer, the current one first, with its release day for machines and people. */
export const VERSIONS = [VERSION, ...Object.keys(RELEASED).filter((v) => v !== VERSION)].map((version) => ({
  version,
  day: RELEASED[version],
  released: written.format(new Date(RELEASED[version])),
  proven: !UNPROVEN.has(version),
}));

/** Publishing a release and promoting the site are separate steps. Keep every
 * download pinned to the version shown, even between those steps. */
export const downloads = (version: string) => `${RELEASES}/download/v${version}`;
/** The page a version's main button leads to when the visitor's system is not known. */
export const releasePage = (version: string) => `${RELEASES}/tag/v${version}`;

/** Built by .github/workflows/release.yml. */
export const SYSTEMS = [
  { id: "mac-arm", name: "macOS, Apple Silicon", button: "Download for Mac", os: "mac", file: "broadside-aarch64-apple-darwin.tar.gz" },
  { id: "mac-intel", name: "macOS, Intel", button: "Download for Mac", os: "mac", file: "broadside-x86_64-apple-darwin.tar.gz" },
  { id: "windows", name: "Windows", button: "Download for Windows", os: "windows", file: "broadside-x86_64-pc-windows-msvc.zip" },
  { id: "linux", name: "Linux, x86-64", button: "Download for Linux", os: "linux", file: "broadside-x86_64-unknown-linux-gnu.tar.gz" },
  { id: "linux-arm", name: "Linux, ARM", button: "Download for Linux", os: "linux", file: "broadside-aarch64-unknown-linux-gnu.tar.gz" },
] as const;
/** What a visitor runs to check that a download was built from this source, with the GitHub CLI. */
export const VERIFY = `gh attestation verify FILE --repo ${new URL(REPO).pathname.slice(1)}`;
/** The browser game as one file, in every release. */
export const GAME_FILE = "broadside.html";

/** The play page as one self-contained file (scripts/offline.mjs), served by the site itself:
 * dist/broadside.html, at /broadside without the extension (vercel.json's cleanUrls; the
 * .html address redirects there). Links set download="broadside.html" for the saved name. */
export const OFFLINE_GAME = "/broadside";
