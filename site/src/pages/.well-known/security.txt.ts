import type { APIRoute } from "astro";
import { REPO, VERSIONS } from "../../lib/site";

// Where to report a security problem, in the format of RFC 9116. The date is required
// and counts from the release, so that every build of a release is the same (deploy.yml
// compares them), and each release moves it on.
const VALID_MS = 360 * 24 * 60 * 60 * 1000;

export const GET: APIRoute = ({ site }) =>
  new Response(
    [
      `Contact: ${REPO}/security/advisories/new`,
      `Expires: ${new Date(Date.parse(VERSIONS[0].day) + VALID_MS).toISOString()}`,
      "Preferred-Languages: en",
      `Canonical: ${new URL("/.well-known/security.txt", site).href}`,
      `Policy: ${REPO}/security/policy`,
      "",
    ].join("\n"),
    { headers: { "Content-Type": "text/plain; charset=utf-8" } },
  );
