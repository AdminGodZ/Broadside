import { instantiate, type Command, type Reply, type Source } from "./runtime";

let run: Awaited<ReturnType<typeof instantiate>>;

addEventListener("message", async ({ data }: MessageEvent<Source | Command>) => {
  try {
    if (!Array.isArray(data)) {
      run = await instantiate(data);
      postMessage({ result: [] } satisfies Reply);
      return;
    }
    const result = run(data);
    postMessage({ result } satisfies Reply, { transfer: result instanceof Float32Array ? [result.buffer] : [] });
  } catch (err) {
    postMessage({ error: err instanceof Error ? err.message : String(err) } satisfies Reply);
  }
});
