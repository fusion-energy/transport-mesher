// Mesh a STEP file with the Rust crates on wasm32-unknown-unknown:
//   node plain.mjs wasm.wasm model.step
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const [module, step] = process.argv.slice(2).map((path) => readFileSync(path));
// No imports: the module must need nothing from its host.
const { instance } = await WebAssembly.instantiate(module, {});
const wasm = instance.exports;

const at = wasm.room(step.length);
new Uint8Array(wasm.memory.buffer, at, step.length).set(step);
const message = () =>
  new TextDecoder().decode(
    new Uint8Array(wasm.memory.buffer, wasm.message(), wasm.message_len()),
  );
let result;
try {
  result = wasm.mesh(at, step.length, 1.0);
} catch (error) {
  throw new Error(`the module trapped: ${message()}`, { cause: error });
}
assert.notEqual(result, 0, message());

const [count] = new Float64Array(wasm.memory.buffer, result, 1);
const [shared, ...rest] = new Float64Array(wasm.memory.buffer, result + 8, count);
const names = ["rod", "tube", "lid"];
const volumes = [Math.PI * 90, Math.PI * 160, 288];
assert.equal(rest.length, 4 * names.length);
// Rod to tube, rod to lid, tube to lid.
assert.equal(shared, 3);
const near = (a, b, within) => assert.ok(Math.abs(a / b - 1) < within, `${a} is not ${b}`);
names.forEach((name, i) => {
  const [cad, facets, tets, n] = rest.slice(4 * i, 4 * i + 4);
  near(cad, volumes[i], 1e-9);
  near(facets, cad, 1e-3);
  near(tets, facets, 1e-9);
  assert.ok(n > 100);
  console.log(`${name}: ${n} tets, volume ${tets.toFixed(4)}, CAD ${cad.toFixed(4)}`);
});
