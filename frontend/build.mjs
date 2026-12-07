// Vercel writes only the public API origin into the static site.
import { writeFileSync } from "node:fs";

const raw = process.env.CUTLIST_API_URL?.trim();
if (!raw) throw new Error("Set CUTLIST_API_URL to the deployed Render API origin.");
const url = new URL(raw);
if (url.protocol !== "https:" || url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
  throw new Error("CUTLIST_API_URL must be an HTTPS origin without credentials or a path.");
}
writeFileSync(new URL("./api-config.js", import.meta.url),
  "window.CUTLIST_API_URL = " + JSON.stringify(url.origin) + ";\n");
