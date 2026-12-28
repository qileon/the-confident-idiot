(function (root) {
  "use strict";

  function decodeBase64(b64) {
    if (typeof Buffer !== "undefined") {
      var buf = Buffer.from(b64, "base64");
      var out = new Uint8Array(buf.length);
      out.set(buf);
      return out;
    }
    var bin = atob(b64);
    var len = bin.length;
    var bytes = new Uint8Array(len);
    for (var i = 0; i < len; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes;
  }

  function decodeTensor(spec) {
    if (spec.dtype === "float32") {
      var raw = decodeBase64(spec.data);
      return new Float32Array(raw.buffer);
    }
    if (spec.dtype === "int8_row") {
      var qBytes = decodeBase64(spec.q);
      var q = new Int8Array(qBytes.buffer);
      var sBytes = decodeBase64(spec.scales);
      var scales = new Float32Array(sBytes.buffer);
      var outRows = spec.shape[0];
      var rowSize = q.length / outRows;
      var w = new Float32Array(q.length);
      for (var r = 0; r < outRows; r++) {
        var s = scales[r];
        var base = r * rowSize;
        for (var j = 0; j < rowSize; j++) {
          w[base + j] = q[base + j] * s;
        }
      }
      return w;
    }
    throw new Error("Unsupported tensor dtype: " + spec.dtype);
  }

  function loadModel(modelSpec) {
    var t = modelSpec.tensors;
    return {
      numClasses: modelSpec.numClasses,
      threshold: typeof modelSpec.threshold === "number" ? modelSpec.threshold : null,
      junkIndex: typeof modelSpec.junkIndex === "number" ? modelSpec.junkIndex : null,
      scoreRule: modelSpec.scoreRule || null,
      conv1W: decodeTensor(t["conv1.weight"]),
      conv1B: decodeTensor(t["conv1.bias"]),
      conv2W: decodeTensor(t["conv2.weight"]),
      conv2B: decodeTensor(t["conv2.bias"]),
      fc1W: decodeTensor(t["fc1.weight"]),
      fc1B: decodeTensor(t["fc1.bias"]),
      fc2W: decodeTensor(t["fc2.weight"]),
      fc2B: decodeTensor(t["fc2.bias"]),
    };
  }

  function conv3x3ReluMaxPool2(input, inC, H, W, weight, bias, outC) {
    var outH = H >> 1;
    var outW = W >> 1;
    var convOut = new Float32Array(outC * H * W);
    var hw = H * W;

    for (var oc = 0; oc < outC; oc++) {
      var b = bias[oc];
      var ocBase = oc * hw;
      for (var y = 0; y < H; y++) {
        for (var x = 0; x < W; x++) {
          var sum = b;
          for (var ic = 0; ic < inC; ic++) {
            var inBase = ic * hw;
            var wBase = (oc * inC + ic) * 9;
            for (var ky = -1; ky <= 1; ky++) {
              var iy = y + ky;
              if (iy < 0 || iy >= H) continue;
              var rowIn = inBase + iy * W;
              var rowW = wBase + (ky + 1) * 3;
              for (var kx = -1; kx <= 1; kx++) {
                var ix = x + kx;
                if (ix < 0 || ix >= W) continue;
                sum += input[rowIn + ix] * weight[rowW + (kx + 1)];
              }
            }
          }
          convOut[ocBase + y * W + x] = sum > 0 ? sum : 0;
        }
      }
    }

    var pooled = new Float32Array(outC * outH * outW);
    var outHW = outH * outW;
    for (var c = 0; c < outC; c++) {
      var cIn = c * hw;
      var cOut = c * outHW;
      for (var py = 0; py < outH; py++) {
        var r0 = cIn + (py * 2) * W;
        var r1 = r0 + W;
        var pRow = cOut + py * outW;
        for (var px = 0; px < outW; px++) {
          var x0 = px * 2;
          var m = convOut[r0 + x0];
          var v1 = convOut[r0 + x0 + 1];
          var v2 = convOut[r1 + x0];
          var v3 = convOut[r1 + x0 + 1];
          if (v1 > m) m = v1;
          if (v2 > m) m = v2;
          if (v3 > m) m = v3;
          pooled[pRow + px] = m;
        }
      }
    }
    return pooled;
  }

  function linear(input, inDim, weight, bias, outDim, relu) {
    var out = new Float32Array(outDim);
    for (var o = 0; o < outDim; o++) {
      var sum = bias[o];
      var base = o * inDim;
      for (var i = 0; i < inDim; i++) {
        sum += input[i] * weight[base + i];
      }
      out[o] = relu ? (sum > 0 ? sum : 0) : sum;
    }
    return out;
  }

  function softmax(logits) {
    var n = logits.length;
    var maxVal = logits[0];
    for (var i = 1; i < n; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    var probs = new Float32Array(n);
    var sum = 0;
    for (var j = 0; j < n; j++) {
      var e = Math.exp(logits[j] - maxVal);
      probs[j] = e;
      sum += e;
    }
    for (var k = 0; k < n; k++) {
      probs[k] /= sum;
    }
    return probs;
  }

  function forwardLogits(model, pixels28x28) {
    var x = new Float32Array(784);
    if (pixels28x28 instanceof Uint8Array || pixels28x28 instanceof Uint8ClampedArray) {
      for (var i = 0; i < 784; i++) {
        x[i] = pixels28x28[i] / 255.0;
      }
    } else {
      for (var j = 0; j < 784; j++) {
        x[j] = pixels28x28[j];
      }
    }
    var h1 = conv3x3ReluMaxPool2(x, 1, 28, 28, model.conv1W, model.conv1B, 16);
    var h2 = conv3x3ReluMaxPool2(h1, 16, 14, 14, model.conv2W, model.conv2B, 32);
    var h3 = linear(h2, 32 * 7 * 7, model.fc1W, model.fc1B, 128, true);
    return linear(h3, 128, model.fc2W, model.fc2B, model.numClasses, false);
  }

  function predict(model, pixels28x28) {
    var logits = forwardLogits(model, pixels28x28);
    var probs = softmax(logits);
    var bestDigit = 0;
    var bestProb = probs[0];
    for (var d = 1; d < 10; d++) {
      if (probs[d] > bestProb) {
        bestProb = probs[d];
        bestDigit = d;
      }
    }
    var result = {
      logits: logits,
      probs: probs,
      digit: bestDigit,
      confidence: bestProb,
      score: bestProb,
      refused: false,
    };
    if (model.junkIndex !== null && model.threshold !== null) {
      var score = 1.0 - probs[model.junkIndex];
      result.score = score;
      result.refused = score < model.threshold;
    }
    return result;
  }

  var api = {
    decodeBase64: decodeBase64,
    loadModel: loadModel,
    forwardLogits: forwardLogits,
    softmax: softmax,
    predict: predict,
  };

  root.IdiotNet = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
