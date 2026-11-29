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

/** Earlier releases the download section still offers, newest first. When releasing, add the
 * version that is being replaced. */
const EARLIER = ["0.1.0"];
/** Every version on offer, the current one first. */
export const VERSIONS = [VERSION, ...EARLIER.filter((v) => v !== VERSION)];

/** Where a version's files are. File names carry no version, so the current version's links go
 * through `latest` and need no release to exist under its own tag while the site is built. */
export const downloads = (version: string) =>
  version === VERSION ? `${RELEASES}/latest/download` : `${RELEASES}/download/v${version}`;
/** The page a version's main button leads to when the visitor's system is not known. */
export const releasePage = (version: string) =>
  version === VERSION ? `${RELEASES}/latest` : `${RELEASES}/tag/v${version}`;

/** Built by .github/workflows/release.yml. */
export const SYSTEMS = [
  { id: "mac-arm", name: "macOS, Apple Silicon", button: "Download for Mac", os: "mac", file: "broadside-aarch64-apple-darwin.tar.gz" },
  { id: "mac-intel", name: "macOS, Intel", button: "Download for Mac", os: "mac", file: "broadside-x86_64-apple-darwin.tar.gz" },
  { id: "windows", name: "Windows", button: "Download for Windows", os: "windows", file: "broadside-x86_64-pc-windows-msvc.zip" },
  { id: "linux", name: "Linux, x86-64", button: "Download for Linux", os: "linux", file: "broadside-x86_64-unknown-linux-gnu.tar.gz" },
  { id: "linux-arm", name: "Linux, ARM", button: "Download for Linux", os: "linux", file: "broadside-aarch64-unknown-linux-gnu.tar.gz" },
] as const;
/** The browser game as one file, in every release. */
export const GAME_FILE = "broadside.html";

/** The play page as one self-contained file (scripts/offline.mjs), served by the site itself:
 * dist/broadside.html, at /broadside without the extension (vercel.json's cleanUrls; the
 * .html address redirects there). Links set download="broadside.html" for the saved name. */
export const OFFLINE_GAME = "/broadside";
