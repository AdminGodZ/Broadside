// The page starts the download at low priority in the head. Pass the stream
// to the worker so its startup overlaps the network without a second fetch.
import wasmUrl from "./broadside.wasm?url";
import EngineWorker from "./engine.worker?worker&inline";
import { instantiate, type Command, type Reply, type Result, type Source } from "./runtime";

export type Engine = (command: Command) => Promise<Result>;

async function source(): Promise<Source> {
  const page = window as { BROADSIDE_WASM?: string; broadsideDownload?: Promise<Response> };
  if (page.BROADSIDE_WASM) return page.BROADSIDE_WASM;
  const download = page.broadsideDownload ?? fetch(wasmUrl, { priority: "low" });
  delete page.broadsideDownload;
  let response = await download;
  // Browsers keep a "not found" under /_astro/ as long as a file (vercel.json). Ask the server itself before giving up.
  if (!response.ok) response = await fetch(wasmUrl, { cache: "reload" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.body ?? response.arrayBuffer();
}

function inWorker(input: Promise<Source>): Promise<Engine> {
  return new Promise((ready, fail) => {
    const worker = new EngineWorker();
    let dead: Error | undefined;
    const waiting: { done: (r: Result) => void; fail: (e: Error) => void }[] = [];
    const engine: Engine = (command) => new Promise((done, reject) => {
      if (dead) return reject(dead);
      waiting.push({ done, fail: reject });
      worker.postMessage(command);
    });
    // The first reply says the worker is ready. Each subsequent one
    // answers the oldest command, including speculative work.
    waiting.push({ done: () => ready(engine), fail: (err) => { worker.terminate(); fail(err); } });
    worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
      const next = waiting.shift()!;
      if ("error" in data) next.fail(new Error(data.error));
      else next.done(data.result);
    });
    const stop = (error: Error) => {
      dead = error;
      for (const w of waiting.splice(0)) w.fail(dead);
    };
    worker.addEventListener("error", (e) => {
      e.preventDefault();
      stop(new Error(e.message || "the engine's worker stopped"));
    });
    input.then(async (data) => {
      if (dead) return;
      if (typeof data === "string") return worker.postMessage(data);
      try {
        worker.postMessage(data, [data]);
      } catch {
        // Some browsers only transfer buffers, not readable streams.
        const bytes = await new Response(data).arrayBuffer();
        worker.postMessage(bytes, [bytes]);
      }
    }).catch(stop);
  });
}

export async function loadEngine(): Promise<{ run: Engine; background: boolean }> {
  const input = source();
  try {
    return { run: await inWorker(input), background: true };
  } catch {
    // A blocked worker usually leaves the original stream intact. Retry
    // only if it died after taking ownership of the response.
    const data = await input;
    const transferred = typeof data !== "string" && (data instanceof ArrayBuffer ? !data.byteLength : data.locked);
    const run = await instantiate(transferred ? await source() : data);
    let queue = Promise.resolve();
    const onPage: Engine = (command) => {
      // Give the shot a frame to paint before an expensive operation on
      // this thread. Hidden tabs may never receive an animation frame.
      const result = queue.then(async () => {
        if (command[0] === "bs_ponder" || command[0] === "bs_update_heat") {
          await new Promise<void>((done) => {
            const timer = setTimeout(done, 50);
            requestAnimationFrame(() => { clearTimeout(timer); setTimeout(done); });
          });
        }
        return run(command);
      });
      queue = result.then(() => {}, () => {});
      return result;
    };
    return { run: onPage, background: false };
  }
}
