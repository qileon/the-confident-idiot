(function () {
  "use strict";

  var net = window.IdiotNet;
  var weights = window.DEMO_WEIGHTS;
  var examplesData = window.DEMO_EXAMPLES;

  var plainModel = net.loadModel(weights.plain);
  var junkModel = net.loadModel(weights.junk_all);
  var fairModel = net.loadModel(weights.fair_all);

  var drawCanvas = document.getElementById("draw-canvas");
  var drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
  var previewCanvas = document.getElementById("preview-canvas");
  var previewCtx = previewCanvas.getContext("2d");
  var clearBtn = document.getElementById("clear-btn");
  var examplesRow = document.getElementById("examples-row");

  var plainAnswerEl = document.getElementById("plain-answer");
  var plainSubEl = document.getElementById("plain-sub");
  var junkAnswerEl = document.getElementById("junk-answer");
  var junkSubEl = document.getElementById("junk-sub");
  var fairAnswerEl = document.getElementById("fair-answer");
  var fairSubEl = document.getElementById("fair-sub");

  var plainBars = buildBars(document.getElementById("plain-bars"));
  var junkBars = buildBars(document.getElementById("junk-bars"));
  var fairBars = buildBars(document.getElementById("fair-bars"));

  // Offscreen canvases for MNIST-style preprocessing
  var cropCanvas = document.createElement("canvas");
  var cropCtx = cropCanvas.getContext("2d");
  var scaledCanvas = document.createElement("canvas");
  var scaledCtx = scaledCanvas.getContext("2d", { willReadFrequently: true });
  var out28Canvas = document.createElement("canvas");
  out28Canvas.width = 28;
  out28Canvas.height = 28;
  var out28Ctx = out28Canvas.getContext("2d", { willReadFrequently: true });

  var isDrawing = false;
  var activePointerId = null;
  var lastX = 0;
  var lastY = 0;
  var hasInk = false;
  var activeExampleId = null;
  var pendingFrame = null;

  var exampleButtons = {};

  function buildBars(container) {
    var rows = [];
    for (var d = 0; d < 10; d++) {
      var row = document.createElement("div");
      row.className = "bar-row";

      var digit = document.createElement("span");
      digit.className = "bar-digit";
      digit.textContent = String(d);

      var track = document.createElement("div");
      track.className = "bar-track";

      var fill = document.createElement("div");
      fill.className = "bar-fill";
      track.appendChild(fill);

      var val = document.createElement("span");
      val.className = "bar-val";
      val.textContent = "0%";

      row.appendChild(digit);
      row.appendChild(track);
      row.appendChild(val);
      container.appendChild(row);
      rows.push({ row: row, fill: fill, val: val });
    }
    return rows;
  }

  function formatPct(p) {
    var pct = Math.round(p * 100);
    if (pct === 100 && p < 0.995) pct = 99;
    if (pct === 0 && p >= 0.005) pct = 1;
    return pct + "%";
  }

  function clearCanvasSurface() {
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  }

  function drawPixelsTo28Canvas(ctx, pixels) {
    var img = ctx.createImageData(28, 28);
    var d = img.data;
    for (var i = 0; i < 784; i++) {
      var v = pixels[i];
      var j = i * 4;
      d[j] = v;
      d[j + 1] = v;
      d[j + 2] = v;
      d[j + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function clearPreview() {
    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, 28, 28);
  }

  function setNeutralCard(answerEl, subEl, bars) {
    answerEl.textContent = "Draw or pick an example";
    answerEl.classList.add("answer-neutral");
    subEl.innerHTML = "&nbsp;";
    for (var d = 0; d < 10; d++) {
      bars[d].row.classList.remove("is-top");
      bars[d].fill.style.width = "0%";
      bars[d].val.textContent = "0%";
    }
  }

  function setNeutralState() {
    setNeutralCard(plainAnswerEl, plainSubEl, plainBars);
    setNeutralCard(junkAnswerEl, junkSubEl, junkBars);
    setNeutralCard(fairAnswerEl, fairSubEl, fairBars);
  }

  function updateBars(bars, probs, highlightDigit) {
    for (var d = 0; d < 10; d++) {
      var p = probs[d];
      bars[d].row.classList.toggle("is-top", d === highlightDigit);
      bars[d].fill.style.width = (p * 100).toFixed(1) + "%";
      bars[d].val.textContent = formatPct(p);
    }
  }

  function renderRefusable(res, answerEl, subEl, bars) {
    answerEl.classList.remove("answer-neutral");
    if (res.refused) {
      answerEl.textContent = "I don't know";
      subEl.textContent = "Looks like junk";
      updateBars(bars, res.probs, -1);
    } else {
      answerEl.textContent = "It's a " + res.digit;
      subEl.textContent = formatPct(res.confidence) + " sure";
      updateBars(bars, res.probs, res.digit);
    }
  }
})();
