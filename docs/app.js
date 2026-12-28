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

  function runInference(pixels28x28) {
    drawPixelsTo28Canvas(previewCtx, pixels28x28);

    var plainRes = net.predict(plainModel, pixels28x28);
    plainAnswerEl.textContent = "It's a " + plainRes.digit;
    plainAnswerEl.classList.remove("answer-neutral");
    plainSubEl.textContent = formatPct(plainRes.confidence) + " sure";
    updateBars(plainBars, plainRes.probs, plainRes.digit);

    renderRefusable(net.predict(junkModel, pixels28x28), junkAnswerEl, junkSubEl, junkBars);
    renderRefusable(net.predict(fairModel, pixels28x28), fairAnswerEl, fairSubEl, fairBars);
  }

  function preprocessDrawing() {
    var w = drawCanvas.width;
    var h = drawCanvas.height;
    var data = drawCtx.getImageData(0, 0, w, h).data;

    var minX = w;
    var minY = h;
    var maxX = -1;
    var maxY = -1;

    for (var y = 0; y < h; y++) {
      var rowOffset = y * w * 4;
      for (var x = 0; x < w; x++) {
        if (data[rowOffset + x * 4] > 0) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX || maxY < minY) {
      return null;
    }

    var bw = maxX - minX + 1;
    var bh = maxY - minY + 1;

    cropCanvas.width = bw;
    cropCanvas.height = bh;
    cropCtx.clearRect(0, 0, bw, bh);
    cropCtx.drawImage(drawCanvas, minX, minY, bw, bh, 0, 0, bw, bh);

    var scale = 20.0 / Math.max(bw, bh);
    var sw = Math.max(1, Math.round(bw * scale));
    var sh = Math.max(1, Math.round(bh * scale));

    scaledCanvas.width = sw;
    scaledCanvas.height = sh;
    scaledCtx.fillStyle = "#000000";
    scaledCtx.fillRect(0, 0, sw, sh);
    scaledCtx.imageSmoothingEnabled = true;
    scaledCtx.imageSmoothingQuality = "high";
    scaledCtx.drawImage(cropCanvas, 0, 0, bw, bh, 0, 0, sw, sh);

    var sData = scaledCtx.getImageData(0, 0, sw, sh).data;
    var mass = 0;
    var sumX = 0;
    var sumY = 0;
    for (var sy = 0; sy < sh; sy++) {
      for (var sx = 0; sx < sw; sx++) {
        var val = sData[(sy * sw + sx) * 4];
        if (val > 0) {
          mass += val;
          sumX += sx * val;
          sumY += sy * val;
        }
      }
    }

    var cx = mass > 0 ? sumX / mass : (sw - 1) / 2;
    var cy = mass > 0 ? sumY / mass : (sh - 1) / 2;

    var ox = Math.round(13.5 - cx);
    var oy = Math.round(13.5 - cy);
    if (ox < 0) ox = 0;
    if (oy < 0) oy = 0;
    if (ox + sw > 28) ox = 28 - sw;
    if (oy + sh > 28) oy = 28 - sh;

    out28Ctx.fillStyle = "#000000";
    out28Ctx.fillRect(0, 0, 28, 28);
    out28Ctx.drawImage(scaledCanvas, ox, oy);

    var outData = out28Ctx.getImageData(0, 0, 28, 28).data;
    var pixels = new Uint8Array(784);
    for (var i = 0; i < 784; i++) {
      pixels[i] = outData[i * 4];
    }
    return pixels;
  }

  function scheduleUpdate() {
    if (pendingFrame !== null) return;
    pendingFrame = window.requestAnimationFrame(function () {
      pendingFrame = null;
      var pixels = preprocessDrawing();
      if (!pixels) {
        clearPreview();
        setNeutralState();
        return;
      }
      runInference(pixels);
    });
  }

  function setActiveExampleButton(id) {
    activeExampleId = id;
    var keys = Object.keys(exampleButtons);
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      exampleButtons[k].setAttribute("aria-pressed", k === id ? "true" : "false");
    }
  }

  function getCanvasCoords(ev) {
    var rect = drawCanvas.getBoundingClientRect();
    var scaleX = drawCanvas.width / rect.width;
    var scaleY = drawCanvas.height / rect.height;
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
    };
  }

  function drawStroke(x0, y0, x1, y1) {
    drawCtx.strokeStyle = "#ffffff";
    drawCtx.fillStyle = "#ffffff";
    drawCtx.lineWidth = 20;
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";

    drawCtx.beginPath();
    drawCtx.moveTo(x0, y0);
    drawCtx.lineTo(x1, y1);
    drawCtx.stroke();
  }

  function drawDot(x, y) {
    drawCtx.fillStyle = "#ffffff";
    drawCtx.beginPath();
    drawCtx.arc(x, y, 10, 0, Math.PI * 2);
    drawCtx.fill();
  }

  drawCanvas.addEventListener("pointerdown", function (ev) {
    if (ev.button !== 0 && ev.pointerType === "mouse") return;
    ev.preventDefault();
    if (activeExampleId !== null) {
      clearCanvasSurface();
      setActiveExampleButton(null);
    }
    isDrawing = true;
    activePointerId = ev.pointerId;
    if (drawCanvas.setPointerCapture) {
      drawCanvas.setPointerCapture(ev.pointerId);
    }
    var pt = getCanvasCoords(ev);
    lastX = pt.x;
    lastY = pt.y;
    hasInk = true;
    drawDot(pt.x, pt.y);
    scheduleUpdate();
  });

  drawCanvas.addEventListener("pointermove", function (ev) {
    if (!isDrawing || ev.pointerId !== activePointerId) return;
    ev.preventDefault();
    var pt = getCanvasCoords(ev);
    drawStroke(lastX, lastY, pt.x, pt.y);
    lastX = pt.x;
    lastY = pt.y;
    scheduleUpdate();
  });

  function endStroke(ev) {
    if (!isDrawing || ev.pointerId !== activePointerId) return;
    isDrawing = false;
    activePointerId = null;
    if (drawCanvas.releasePointerCapture && drawCanvas.hasPointerCapture && drawCanvas.hasPointerCapture(ev.pointerId)) {
      drawCanvas.releasePointerCapture(ev.pointerId);
    }
    scheduleUpdate();
  }

  drawCanvas.addEventListener("pointerup", endStroke);
  drawCanvas.addEventListener("pointercancel", endStroke);

  clearBtn.addEventListener("click", function () {
    isDrawing = false;
    activePointerId = null;
    hasInk = false;
    setActiveExampleButton(null);
    clearCanvasSurface();
    clearPreview();
    setNeutralState();
  });

  function selectExample(ex, pixels) {
    isDrawing = false;
    activePointerId = null;
    hasInk = false;
    setActiveExampleButton(ex.id);

    // Display the example on the main pad and pass it unprocessed to the networks
    drawPixelsTo28Canvas(out28Ctx, pixels);
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = false;
    drawCtx.drawImage(out28Canvas, 0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = true;

    runInference(pixels);
  }

  function shortCaption(ex) {
    if (ex.category === "digit") return ex.label.replace("Digit ", "");
    if (ex.category === "letter") return ex.label.replace("Letter ", "");
    return ex.label;
  }

  function renderExamples() {
    var list = examplesData.examples;
    for (var i = 0; i < list.length; i++) {
      (function (ex) {
        var pixels = net.decodeBase64(ex.pixels);
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "example-btn";
        btn.setAttribute("aria-label", "Example: " + ex.label);
        btn.setAttribute("aria-pressed", "false");

        var thumb = document.createElement("canvas");
        thumb.className = "example-thumb";
        thumb.width = 28;
        thumb.height = 28;
        thumb.setAttribute("aria-hidden", "true");
        drawPixelsTo28Canvas(thumb.getContext("2d"), pixels);

        var cap = document.createElement("span");
        cap.className = "example-caption";
        cap.textContent = shortCaption(ex);

        btn.appendChild(thumb);
        btn.appendChild(cap);
        btn.addEventListener("click", function () {
          selectExample(ex, pixels);
        });

        examplesRow.appendChild(btn);
        exampleButtons[ex.id] = btn;
      })(list[i]);
    }
  }

  clearCanvasSurface();
  clearPreview();
  setNeutralState();
  renderExamples();
})();
