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
})(typeof globalThis !== "undefined" ? globalThis : window);
