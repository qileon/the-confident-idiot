"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const weightsPath = path.join(__dirname, "..", "docs", "weights.js");
const weights = require(weightsPath);
const examplesData = require(path.join(__dirname, "..", "docs", "examples.js"));
const net = require(path.join(__dirname, "..", "docs", "net.js"));

const TOLERANCE = 0.02;

const weightsBytes = fs.statSync(weightsPath).size;
assert.ok(weightsBytes < 2 * 1024 * 1024, `docs/weights.js must be under 2 MB (got ${weightsBytes} bytes)`);

const plainModel = net.loadModel(weights.plain);
const junkModel = net.loadModel(weights.junk_all);
const fairModel = net.loadModel(weights.fair_all);

assert.equal(plainModel.numClasses, 10, "plain model must have 10 classes");
assert.equal(junkModel.numClasses, 11, "junk_all model must have 11 classes");
assert.equal(typeof junkModel.threshold, "number", "junk_all must have a numeric threshold");
assert.equal(fairModel.numClasses, 11, "fair_all model must have 11 classes");
assert.equal(typeof fairModel.threshold, "number", "fair_all must have a numeric threshold");
assert.equal(examplesData.examples.length, 14, "expected 14 demo examples");

let maxPlainErr = 0;
let maxJunkErr = 0;
let maxFairErr = 0;

const byId = new Map();

for (const ex of examplesData.examples) {
  byId.set(ex.id, ex);
  const pixels = net.decodeBase64(ex.pixels);
  assert.equal(pixels.length, 784, `${ex.id}: expected 784 pixels`);

  const plainOut = net.predict(plainModel, pixels);
  assert.equal(plainOut.probs.length, ex.pytorch.plain.length);
  for (let i = 0; i < plainOut.probs.length; i++) {
    const err = Math.abs(plainOut.probs[i] - ex.pytorch.plain[i]);
    if (err > maxPlainErr) maxPlainErr = err;
    assert.ok(
      err <= TOLERANCE,
      `${ex.id} plain class ${i}: JS=${plainOut.probs[i].toFixed(6)} PyTorch=${ex.pytorch.plain[i].toFixed(6)} diff=${err.toFixed(6)}`
    );
  }

  const junkOut = net.predict(junkModel, pixels);
  assert.equal(junkOut.probs.length, ex.pytorch.junk_all.length);
  for (let i = 0; i < junkOut.probs.length; i++) {
    const err = Math.abs(junkOut.probs[i] - ex.pytorch.junk_all[i]);
    if (err > maxJunkErr) maxJunkErr = err;
    assert.ok(
      err <= TOLERANCE,
      `${ex.id} junk_all class ${i}: JS=${junkOut.probs[i].toFixed(6)} PyTorch=${ex.pytorch.junk_all[i].toFixed(6)} diff=${err.toFixed(6)}`
    );
  }

  const junkScoreErr = Math.abs(junkOut.score - ex.pytorch.junk_score);
  assert.ok(
    junkScoreErr <= TOLERANCE,
    `${ex.id} junk score: JS=${junkOut.score.toFixed(6)} PyTorch=${ex.pytorch.junk_score.toFixed(6)}`
  );
  assert.equal(
    junkOut.refused,
    ex.pytorch.junk_refused,
    `${ex.id} junk_all refusal mismatch: JS=${junkOut.refused} PyTorch=${ex.pytorch.junk_refused}`
  );

  const fairOut = net.predict(fairModel, pixels);
  assert.equal(fairOut.probs.length, ex.pytorch.fair_all.length);
  for (let i = 0; i < fairOut.probs.length; i++) {
    const err = Math.abs(fairOut.probs[i] - ex.pytorch.fair_all[i]);
    if (err > maxFairErr) maxFairErr = err;
    assert.ok(
      err <= TOLERANCE,
      `${ex.id} fair_all class ${i}: JS=${fairOut.probs[i].toFixed(6)} PyTorch=${ex.pytorch.fair_all[i].toFixed(6)} diff=${err.toFixed(6)}`
    );
  }

  const fairScoreErr = Math.abs(fairOut.score - ex.pytorch.fair_score);
  assert.ok(
    fairScoreErr <= TOLERANCE,
    `${ex.id} fair score: JS=${fairOut.score.toFixed(6)} PyTorch=${ex.pytorch.fair_score.toFixed(6)}`
  );
  assert.equal(
    fairOut.refused,
    ex.pytorch.fair_refused,
    `${ex.id} fair_all refusal mismatch: JS=${fairOut.refused} PyTorch=${ex.pytorch.fair_refused}`
  );
}

// Verify the two EMNIST digits ("Other 3" and "Other 7")
for (const digit of [3, 7]) {
  const ex = byId.get(`other_digit_${digit}`);
  assert.ok(ex, `missing other_digit_${digit}`);
  assert.equal(ex.label, `Other ${digit}`);
  const pixels = net.decodeBase64(ex.pixels);
  const junkOut = net.predict(junkModel, pixels);
  const fairOut = net.predict(fairModel, pixels);
  assert.equal(junkOut.refused, true, `Other ${digit} must be refused by junk_all`);
  assert.equal(fairOut.refused, false, `Other ${digit} must be answered by fair_all`);
  assert.equal(fairOut.digit, digit, `Other ${digit} must be classified as ${digit} by fair_all`);
}

assert.ok(byId.has("scribble"), "expected single scribble example");
assert.equal(byId.get("scribble").label, "Scribble");

console.log(
  `PASS: ${examplesData.examples.length} examples verified ` +
    `(weights=${(weightsBytes / 1024).toFixed(1)} KB, max plain diff=${maxPlainErr.toFixed(6)}, ` +
    `max junk_all diff=${maxJunkErr.toFixed(6)}, max fair_all diff=${maxFairErr.toFixed(6)}, tol=${TOLERANCE})`
);
