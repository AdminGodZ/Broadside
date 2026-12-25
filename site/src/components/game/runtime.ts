// Shared by the inline worker and the fallback for browsers that block workers.
export type Source = string | ArrayBuffer | ReadableStream<Uint8Array>;
export type Command =
  | ["bs_new_game", number]
  | ["bs_set_fleet", ...number[]]
  | ["bs_player_fire", number]
  | ["bs_engine_fire"]
  | ["bs_ponder"]
  | ["bs_update_heat"]
  | ["bs_reveal"]
  | ["bs_finish"]
  | ["bs_prepare"];
export type Result = number[] | Float32Array<ArrayBuffer>;
export type Reply = { result: Result } | { error: string };

function decode(base64: string) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

export async function instantiate(source: Source) {
  // The offline file embeds the same engine, gzip compressed. No fetch,
  // including data: URLs, is needed to play it from disk.
  if (typeof source === "string") {
    source = new Response(decode(source)).body!.pipeThrough(new DecompressionStream("gzip"));
  }
  if (typeof WebAssembly.compileStreaming !== "function" && !(source instanceof ArrayBuffer)) {
    source = await new Response(source).arrayBuffer();
  }
  const module = source instanceof ArrayBuffer
    ? await WebAssembly.compile(source)
    : await WebAssembly.compileStreaming(new Response(source, { headers: { "Content-Type": "application/wasm" } }));
  const { exports } = await WebAssembly.instantiate(module, {});
  const memory = exports.memory as WebAssembly.Memory;
  const api = exports as Record<string, (...args: number[]) => number>;

  return ([op, ...args]: Command): Result => {
    const value = api[op](...args);
    // Read memory.buffer *after* the call, which may have grown memory.
    switch (op) {
      case "bs_update_heat": return new Float32Array(memory.buffer, value, 100).slice();
      case "bs_reveal": return Array.from(new Uint8Array(memory.buffer, value, 5));
      case "bs_player_fire": return [value, api.bs_player_won()];
      case "bs_engine_fire": return [value, api.bs_engine_won()];
      case "bs_set_fleet": return [value];
      default: return [];
    }
  };
}
