/* AI Music Studio - Pro Multi-Track Web Audio DAW Editor (/editor) */
(() => {
  const RULER_H = 38;
  const TRACK_H = 96;
  const CLIP_HEAD_H = 16;
  const TRACK_COLORS = ["#d8a15c", "#7fc8a0", "#7ba7e0", "#c98be0", "#e07b6a", "#5ec4c4"];

  const PRESETS = {
    flat:      { pitch: 0.0,  comp: 0,  low: 0.0, mid: 0.0,  high: 0.0, reverb: 0 },
    folk_up:   { pitch: 1.0,  comp: 25, low: 1.5, mid: -1.0, high: 1.0, reverb: 6 },
    decoupled: { pitch: -1.5, comp: 30, low: 1.5, mid: -1.5, high: 1.2, reverb: 14 },
    folk_down: { pitch: -1.0, comp: 20, low: 1.5, mid: -1.0, high: 0.8, reverb: 8 },
    master:    { pitch: 0.0,  comp: 35, low: 1.2, mid: -1.0, high: 1.2, reverb: 5 },
  };

  let song = null;
  let audioCtx = null;
  let masterChain = null;
  let sharedIR = null;
  let activeSources = [];
  let rafId = null;

  // Timeline state
  let tracks = [];
  let markers = [];       // [{ label, start, end, chords }]
  let showMarkers = true;
  let autoMode = false;
  let selectedTrackId = null;
  let selectedClipId = null;
  let snapEnabled = true;
  let pxPerSec = 10;
  let playhead = 0;
  let hoverSec = null;
  let isPlaying = false;
  let playStartCtx = 0;
  let playStartPos = 0;
  let loopEnabled = false;
  let selRange = null;
  let undoStack = [];
  let redoStack = [];
  let idSeq = 1;
  let drag = null;

  // Mic recording state
  let mediaRec = null;
  let recChunks = [];
  let recStream = null;
  let recStartPos = 0;
  let recCount = 0;

  const nextId = () => "id_" + (idSeq++);
  const defaultTrackFx = () => ({ low: 0, mid: 0, high: 0, reverb: 0 });

  function fmtTc(sec) {
    const s = Math.max(0, sec || 0);
    const m = Math.floor(s / 60);
    const r = (s % 60).toFixed(1).padStart(4, "0");
    return `${String(m).padStart(2, "0")}:${r}`;
  }

  function totalDuration() {
    let max = 0;
    for (const tr of tracks) {
      for (const c of tr.clips) {
        const end = c.start + c.duration;
        if (end > max) max = end;
      }
    }
    return Math.max(max, 1);
  }

  function getSelectedTrack() {
    return tracks.find(t => t.id === selectedTrackId) || tracks[0] || null;
  }

  function getSelectedClip() {
    for (const tr of tracks) {
      const c = tr.clips.find(x => x.id === selectedClipId);
      if (c) return { track: tr, clip: c };
    }
    return null;
  }

  function cloneState() {
    return {
      tracks: tracks.map(t => ({
        ...t,
        fx: { ...(t.fx || defaultTrackFx()) },
        automation: (t.automation || []).map(pt => ({ ...pt })),
        clips: t.clips.map(c => ({ ...c })),
      })),
      selectedTrackId,
      selectedClipId,
      selRange: selRange ? { ...selRange } : null,
    };
  }

  function pushUndo() {
    undoStack.push(cloneState());
    if (undoStack.length > 40) undoStack.shift();
    redoStack = [];
    syncUndoBtns();
  }

  function restoreState(snap) {
    stopAudio();
    tracks = snap.tracks;
    selectedTrackId = snap.selectedTrackId;
    selectedClipId = snap.selectedClipId;
    selRange = snap.selRange;
    renderTrackHeaders();
    syncClipBar();
    drawTimeline();
    syncUndoBtns();
  }

  function syncUndoBtns() {
    $("dawUndo").disabled = undoStack.length === 0;
    $("dawRedo").disabled = redoStack.length === 0;
  }

  function snapTime(sec, excludeClipId = null) {
    if (!snapEnabled) return Math.max(0, sec);
    const threshSec = 8 / pxPerSec;
    const candidates = [0, playhead];
    const grid = pxPerSec >= 35 ? 0.5 : (pxPerSec >= 15 ? 1 : 2);
    candidates.push(Math.round(sec / grid) * grid);
    for (const m of markers) candidates.push(m.start);
    for (const tr of tracks) {
      for (const c of tr.clips) {
        if (c.id === excludeClipId) continue;
        candidates.push(c.start, c.start + c.duration);
      }
    }
    let best = sec, bestDist = threshSec;
    for (const cand of candidates) {
      const d = Math.abs(sec - cand);
      if (d < bestDist) { bestDist = d; best = cand; }
    }
    return Math.max(0, best);
  }

  function buildPeaks(buffer, buckets = 2400) {
    const ch0 = buffer.getChannelData(0);
    const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : null;
    const len = ch0.length;
    const step = Math.max(1, Math.floor(len / buckets));
    const peaks = new Float32Array(Math.ceil(len / step));
    let maxVal = 1e-5;
    for (let i = 0, b = 0; i < len; i += step, b++) {
      let pk = 0;
      const end = Math.min(len, i + step);
      for (let j = i; j < end; j += 4) {
        const v0 = Math.abs(ch0[j]);
        const v1 = ch1 ? Math.abs(ch1[j]) : 0;
        const v = v0 > v1 ? v0 : v1;
        if (v > pk) pk = v;
      }
      peaks[b] = pk;
      if (pk > maxVal) maxVal = pk;
    }
    for (let i = 0; i < peaks.length; i++) peaks[i] /= maxVal;
    return peaks;
  }

  function createImpulseResponse(ctx, duration = 1.25, decay = 3.1) {
    const rate = ctx.sampleRate;
    const length = Math.floor(rate * duration);
    const ir = ctx.createBuffer(2, length, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / length, decay);
      }
    }
    return ir;
  }

  function ensureAudioCtx() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC({ sampleRate: 48000 });
      sharedIR = createImpulseResponse(audioCtx, 1.25, 3.1);
      masterChain = buildMasterChain(audioCtx, sharedIR);
      masterChain.output.connect(audioCtx.destination);
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  let fxBypass = false;
  let lastTickCtx = 0;

  function readFx() {
    if (fxBypass) return { pitch: 0, comp: 0, low: 0, mid: 0, high: 0, reverb: 0 };
    return {
      pitch: parseFloat($("edPitch").value) || 0,
      comp: parseFloat($("edComp").value) || 0,
      low: parseFloat($("edLow").value) || 0,
      mid: parseFloat($("edMid").value) || 0,
      high: parseFloat($("edHigh").value) || 0,
      reverb: (parseFloat($("edReverb").value) || 0) / 100,
    };
  }

  function buildMasterChain(ctx, irBuf) {
    const input = ctx.createGain();
    const eqLow = ctx.createBiquadFilter();
    eqLow.type = "lowshelf"; eqLow.frequency.value = 220;
    const eqMid = ctx.createBiquadFilter();
    eqMid.type = "peaking"; eqMid.frequency.value = 2500; eqMid.Q.value = 1.0;
    const eqHigh = ctx.createBiquadFilter();
    eqHigh.type = "highshelf"; eqHigh.frequency.value = 6000;

    const comp = ctx.createDynamicsCompressor();
    comp.knee.value = 18; comp.attack.value = 0.008; comp.release.value = 0.18;
    const compMakeup = ctx.createGain();

    const dry = ctx.createGain();
    const wet = ctx.createGain();
    const convolver = ctx.createConvolver();
    convolver.buffer = irBuf || createImpulseResponse(ctx, 1.8, 2.6);

    const outGain = ctx.createGain();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.78;

    input.connect(eqLow); eqLow.connect(eqMid); eqMid.connect(eqHigh);
    eqHigh.connect(comp); comp.connect(compMakeup);
    compMakeup.connect(dry); compMakeup.connect(convolver); convolver.connect(wet);
    dry.connect(outGain); wet.connect(outGain); outGain.connect(analyser);

    const chain = { input, eqLow, eqMid, eqHigh, comp, compMakeup, dry, wet, analyser, output: analyser };
    applyFxToChain(chain, readFx(), ctx.currentTime);
    return chain;
  }

  function applyFxToChain(chain, fx, now = 0) {
    if (!chain) return;
    const tc = 0.015;
    chain.eqLow.gain.setTargetAtTime(fx.low, now, tc);
    chain.eqMid.gain.setTargetAtTime(fx.mid, now, tc);
    chain.eqHigh.gain.setTargetAtTime(fx.high, now, tc);
    const cAmt = fx.comp / 100;
    chain.comp.threshold.setTargetAtTime(cAmt > 0.01 ? -6 - cAmt * 26 : 0, now, tc);
    chain.comp.ratio.setTargetAtTime(cAmt > 0.01 ? 1 + cAmt * 8 : 1, now, tc);
    chain.compMakeup.gain.setTargetAtTime(1 + cAmt * 0.65, now, tc);
    chain.wet.gain.setTargetAtTime(fx.reverb * 1.4, now, tc);
    chain.dry.gain.setTargetAtTime(1 - fx.reverb * 0.45, now, tc);
  }

  function syncFxLabels() {
    const rawPitch = parseFloat($("edPitch").value) || 0;
    const rawComp = parseFloat($("edComp").value) || 0;
    const rawLow = parseFloat($("edLow").value) || 0;
    const rawMid = parseFloat($("edMid").value) || 0;
    const rawHigh = parseFloat($("edHigh").value) || 0;
    const rawRev = parseFloat($("edReverb").value) || 0;
    $("edPitchVal").textContent = (rawPitch >= 0 ? "+" : "") + rawPitch.toFixed(2) + " st";
    $("edCompVal").textContent = Math.round(rawComp) + "%";
    $("edLowVal").textContent = (rawLow >= 0 ? "+" : "") + rawLow.toFixed(1) + " dB";
    $("edMidVal").textContent = (rawMid >= 0 ? "+" : "") + rawMid.toFixed(1) + " dB";
    $("edHighVal").textContent = (rawHigh >= 0 ? "+" : "") + rawHigh.toFixed(1) + " dB";
    $("edReverbVal").textContent = Math.round(rawRev) + "%";
    if (audioCtx && masterChain) {
      const fx = readFx();
      applyFxToChain(masterChain, fx, audioCtx.currentTime);
      const rate = Math.pow(2, fx.pitch / 12);
      for (const s of activeSources) {
        try { s.src.playbackRate.setTargetAtTime(rate, audioCtx.currentTime, 0.015); } catch (_) {}
      }
    }
  }

  function evalAutoValue(pts, t) {
    if (!pts || !pts.length) return 1.0;
    const sorted = pts.slice().sort((a, b) => a.t - b.t);
    if (t <= sorted[0].t) return sorted[0].v;
    if (t >= sorted[sorted.length - 1].t) return sorted[sorted.length - 1].v;
    for (let i = 0; i < sorted.length - 1; i++) {
      const a = sorted[i], b = sorted[i + 1];
      if (t >= a.t && t <= b.t) {
        const frac = (t - a.t) / Math.max(0.001, b.t - a.t);
        return a.v + (b.v - a.v) * frac;
      }
    }
    return 1.0;
  }

  function scheduleTracks(ctx, dest, startPos, endPos, fx, irBuf) {
    const rate = Math.pow(2, fx.pitch / 12);
    const anySolo = tracks.some(t => t.solo);
    const nodes = [];
    const baseTime = ctx.currentTime;

    for (const tr of tracks) {
      if (tr.mute || (anySolo && !tr.solo)) continue;
      const tfx = tr.fx || defaultTrackFx();

      // Per-track chain: trAutoGain -> trEqLow -> trEqMid -> trEqHigh -> (dry + reverb) -> trGain -> trPan -> dest
      const trAutoGain = ctx.createGain();
      const autoPts = (tr.automation || []).slice().sort((a, b) => a.t - b.t);
      if (autoPts.length) {
        trAutoGain.gain.setValueAtTime(evalAutoValue(autoPts, startPos), baseTime);
        for (const pt of autoPts) {
          if (pt.t > startPos && (endPos === null || pt.t <= endPos)) {
            trAutoGain.gain.linearRampToValueAtTime(pt.v, baseTime + (pt.t - startPos) / rate);
          }
        }
      } else {
        trAutoGain.gain.setValueAtTime(1.0, baseTime);
      }

      const eqLow = ctx.createBiquadFilter();
      eqLow.type = "peaking"; eqLow.frequency.value = 120; eqLow.Q.value = 1.2; eqLow.gain.value = tfx.low || 0;
      const eqMid = ctx.createBiquadFilter();
      eqMid.type = "peaking"; eqMid.frequency.value = 3200; eqMid.Q.value = 1.5; eqMid.gain.value = tfx.mid || 0;
      const eqHigh = ctx.createBiquadFilter();
      eqHigh.type = "peaking"; eqHigh.frequency.value = 10000; eqHigh.Q.value = 1.0; eqHigh.gain.value = tfx.high || 0;

      const trDry = ctx.createGain();
      const trWet = ctx.createGain();
      const trRev = (tfx.reverb || 0) / 100;
      trDry.gain.value = 1 - trRev * 0.35;
      trWet.gain.value = trRev;

      const trGain = ctx.createGain();
      trGain.gain.value = tr.volume;
      const trPan = ctx.createStereoPanner();
      trPan.pan.value = tr.pan;

      trAutoGain.connect(eqLow); eqLow.connect(eqMid); eqMid.connect(eqHigh);
      eqHigh.connect(trDry); trDry.connect(trGain);
      if (trRev > 0.005 || ctx === audioCtx) {
        const conv = ctx.createConvolver();
        conv.buffer = irBuf || createImpulseResponse(ctx, 1.25, 3.1);
        eqHigh.connect(conv); conv.connect(trWet); trWet.connect(trGain);
      }
      trGain.connect(trPan); trPan.connect(dest);

      const trNodes = { trGain, trPan, eqLow, eqMid, eqHigh, trDry, trWet, trackId: tr.id };

      for (const c of tr.clips) {
        const cStart = c.start, cEnd = c.start + c.duration;
        if (cEnd <= startPos || (endPos !== null && cStart >= endPos)) continue;
        const playFrom = Math.max(cStart, startPos);
        const playTo = endPos !== null ? Math.min(cEnd, endPos) : cEnd;
        const when = baseTime + (playFrom - startPos) / rate;
        const offsetInClip = playFrom - cStart;
        const bufOffset = c.offset + offsetInClip;
        const srcDur = Math.max(0.01, playTo - playFrom);

        const src = ctx.createBufferSource();
        src.buffer = tr.buffer;
        src.playbackRate.value = rate;

        const clipGain = ctx.createGain();
        const gVal = c.gain ?? 1;
        const realDur = srcDur / rate;

        clipGain.gain.setValueAtTime(gVal, when);
        if (c.fadeIn > 0.05 && offsetInClip < c.fadeIn) {
          const remIn = (c.fadeIn - offsetInClip) / rate;
          const startGain = (offsetInClip / c.fadeIn) * gVal;
          clipGain.gain.setValueAtTime(Math.max(0.0001, startGain), when);
          clipGain.gain.linearRampToValueAtTime(gVal, when + Math.min(realDur, remIn));
        }
        if (c.fadeOut > 0.05) {
          const fadeStartInClip = c.duration - c.fadeOut;
          if (playTo > cStart + fadeStartInClip) {
            const fWhen = when + Math.max(0, (cStart + fadeStartInClip - playFrom) / rate);
            clipGain.gain.setValueAtTime(gVal, fWhen);
            clipGain.gain.linearRampToValueAtTime(0.0001, when + realDur);
          }
        }

        src.connect(clipGain);
        clipGain.connect(trAutoGain);
        src.start(when, bufOffset, srcDur);
        nodes.push({ src, ...trNodes });
      }
    }
    return nodes;
  }

  function clearSpectrum() {
    const sc = $("dawSpec");
    if (sc) sc.getContext("2d").clearRect(0, 0, sc.width, sc.height);
    if ($("dawLufs")) { $("dawLufs").textContent = "-∞ LUFS"; $("dawLufs").style.color = "var(--muted)"; }
  }

  function drawSpectrum(freqBuf) {
    const sc = $("dawSpec");
    if (!sc) return;
    const sctx = sc.getContext("2d");
    const W = sc.width, H = sc.height;
    sctx.clearRect(0, 0, W, H);
    const bars = 26, bw = W / bars;
    for (let i = 0; i < bars; i++) {
      const idx = Math.floor((i / bars) * (freqBuf.length * 0.65));
      const v = freqBuf[idx] / 255;
      const bh = Math.max(2, v * (H - 4));
      sctx.fillStyle = v > 0.8 ? "#e07b6a" : (v > 0.45 ? "#d8a15c" : "#7fc8a0");
      sctx.fillRect(i * bw + 1, H - bh - 1, Math.max(2, bw - 2), bh);
    }
  }

  function stopAudio() {
    isPlaying = false;
    for (const s of activeSources) {
      try { s.src.stop(); s.src.disconnect(); } catch (_) {}
    }
    activeSources = [];
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    $("dawPlay").textContent = "Play";
    $("dawVu").style.width = "0%";
    clearSpectrum();
  }
  window.pauseDawEditor = () => { if (isPlaying) stopAudio(); };

  function startAudio() {
    if (!tracks.length) return;
    if (window.pauseGlobalPlayer) window.pauseGlobalPlayer();
    const ctx = ensureAudioCtx();
    stopAudio();

    const fx = readFx();
    applyFxToChain(masterChain, fx, ctx.currentTime);
    const dur = totalDuration();
    let startPos = playhead;
    let endPos = null;
    if (loopEnabled && selRange && selRange.end > selRange.start + 0.1) {
      if (startPos < selRange.start || startPos >= selRange.end) startPos = selRange.start;
      endPos = selRange.end;
    } else if (startPos >= dur - 0.05) {
      startPos = 0;
    }

    playhead = startPos;
    playStartPos = startPos;
    playStartCtx = ctx.currentTime;
    lastTickCtx = ctx.currentTime;
    activeSources = scheduleTracks(ctx, masterChain.input, startPos, endPos, fx, sharedIR);
    isPlaying = true;
    $("dawPlay").textContent = "Pause";

    const floatBuf = new Float32Array(masterChain.analyser.fftSize);
    const freqBuf = new Uint8Array(masterChain.analyser.frequencyBinCount);
    let smoothRms = 0;

    const tick = () => {
      if (!isPlaying) return;
      const nowCtx = ctx.currentTime;
      const dt = Math.max(0, nowCtx - lastTickCtx);
      lastTickCtx = nowCtx;
      const rate = Math.pow(2, readFx().pitch / 12);
      playhead += dt * rate;
      const limit = (loopEnabled && selRange && selRange.end > selRange.start + 0.1) ? selRange.end : dur;
      if (playhead >= limit && !mediaRec) {
        if (loopEnabled && selRange && selRange.end > selRange.start + 0.1) {
          playhead = selRange.start;
          startAudio();
          return;
        }
        playhead = limit;
        stopAudio();
        drawTimeline();
        updateTimecode();
        return;
      }

      masterChain.analyser.getFloatTimeDomainData(floatBuf);
      masterChain.analyser.getByteFrequencyData(freqBuf);
      let peak = 0, sumSq = 0;
      for (let i = 0; i < floatBuf.length; i++) {
        const a = Math.abs(floatBuf[i]);
        if (a > peak) peak = a;
        sumSq += a * a;
      }
      const rms = Math.sqrt(sumSq / floatBuf.length);
      smoothRms = smoothRms * 0.85 + rms * 0.15;
      const lufs = smoothRms > 1e-5 ? (20 * Math.log10(smoothRms) - 0.691) : -60;
      const peakDb = peak > 1e-5 ? (20 * Math.log10(peak)) : -60;

      $("dawVu").style.width = Math.min(100, Math.round(peak * 115)) + "%";
      const lufsEl = $("dawLufs");
      if (lufsEl) {
        lufsEl.textContent = lufs <= -58 ? "-∞ LUFS" : `${lufs.toFixed(1)} LUFS · ${peakDb.toFixed(1)}dB`;
        lufsEl.style.color = peakDb > -0.8 ? "#e07b6a" : (lufs >= -16 && lufs <= -12 ? "#7fc8a0" : "var(--text)");
      }
      drawSpectrum(freqBuf);

      const scroll = $("dawScroll");
      const phX = playhead * pxPerSec;
      if (phX > scroll.scrollLeft + scroll.clientWidth - 40) {
        scroll.scrollLeft = phX - scroll.clientWidth * 0.25;
      }

      updateTimecode();
      drawTimeline();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  function updateTimecode() {
    $("dawTime").textContent = `${fmtTc(playhead)} / ${fmtTc(totalDuration())}`;
  }

  /* ---------- track headers & clip/track inspector ---------- */
  function renderTrackHeaders() {
    $("dawTrackCount").textContent = String(tracks.length);
    $("dawTrackHeaders").innerHTML = tracks.map(t => `
      <div class="daw-tr-head ${t.id === selectedTrackId ? "sel" : ""}" data-tid="${t.id}">
        <div class="daw-tr-top">
          <span class="daw-tr-name" style="color:${t.color}" title="${escHtml(t.name)}">${escHtml(t.name)}</span>
          <div class="daw-ms">
            <button data-act="mute" class="${t.mute ? "m-on" : ""}" title="Mute">M</button>
            <button data-act="solo" class="${t.solo ? "s-on" : ""}" title="Solo">S</button>
            ${tracks.length > 1 ? `<button data-act="rm" title="Hapus track">×</button>` : ""}
          </div>
        </div>
        <div class="daw-tr-knobs">
          <label style="margin:0">Vol ${Math.round(t.volume * 100)}%
            <input type="range" data-k="vol" min="0" max="1.5" step="0.05" value="${t.volume}">
          </label>
          <label style="margin:0">Pan ${t.pan === 0 ? "C" : (t.pan < 0 ? "L" + Math.round(-t.pan * 100) : "R" + Math.round(t.pan * 100))}
            <input type="range" data-k="pan" min="-1" max="1" step="0.05" value="${t.pan}">
          </label>
        </div>
      </div>
    `).join("");

    $("dawTrackHeaders").querySelectorAll(".daw-tr-head").forEach(el => {
      const tid = el.dataset.tid;
      const tr = tracks.find(x => x.id === tid);
      el.onclick = (e) => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "BUTTON") return;
        selectedTrackId = tid;
        if (tr.clips.length && !tr.clips.some(c => c.id === selectedClipId)) selectedClipId = tr.clips[0].id;
        renderTrackHeaders(); syncClipBar(); drawTimeline();
      };
      el.querySelectorAll("button").forEach(btn => btn.onclick = () => {
        const act = btn.dataset.act;
        if (act === "mute") tr.mute = !tr.mute;
        if (act === "solo") tr.solo = !tr.solo;
        if (act === "rm") {
          pushUndo();
          tracks = tracks.filter(x => x.id !== tid);
          if (selectedTrackId === tid) selectedTrackId = tracks[0]?.id || null;
        }
        renderTrackHeaders(); syncClipBar(); drawTimeline();
        if (isPlaying) startAudio();
      });
      el.querySelectorAll("input").forEach(inp => inp.oninput = () => {
        if (inp.dataset.k === "vol") {
          tr.volume = parseFloat(inp.value);
          inp.parentElement.firstChild.textContent = `Vol ${Math.round(tr.volume * 100)}% `;
          for (const s of activeSources) if (s.trackId === tid) s.trGain.gain.value = tr.volume;
        } else {
          tr.pan = parseFloat(inp.value);
          inp.parentElement.firstChild.textContent = `Pan ${tr.pan === 0 ? "C" : (tr.pan < 0 ? "L" + Math.round(-tr.pan * 100) : "R" + Math.round(tr.pan * 100))} `;
          for (const s of activeSources) if (s.trackId === tid) s.trPan.pan.value = tr.pan;
        }
      });
    });
  }

  function syncClipBar() {
    const tr = getSelectedTrack();
    const sel = getSelectedClip();
    if (tr) {
      const tfx = tr.fx || (tr.fx = defaultTrackFx());
      $("trEqLow").value = tfx.low; $("trEqLowVal").textContent = (tfx.low >= 0 ? "+" : "") + tfx.low + "dB";
      $("trEqMid").value = tfx.mid; $("trEqMidVal").textContent = (tfx.mid >= 0 ? "+" : "") + tfx.mid + "dB";
      $("trEqHigh").value = tfx.high; $("trEqHighVal").textContent = (tfx.high >= 0 ? "+" : "") + tfx.high + "dB";
      $("trRev").value = tfx.reverb; $("trRevVal").textContent = Math.round(tfx.reverb) + "%";
      $("trEqLow").disabled = $("trEqMid").disabled = $("trEqHigh").disabled = $("trRev").disabled = false;
    } else {
      $("trEqLow").disabled = $("trEqMid").disabled = $("trEqHigh").disabled = $("trRev").disabled = true;
    }
    if (!sel) {
      $("dawClipTitle").textContent = tr ? tr.name : "Track/Clip: None";
      $("clipFadeIn").disabled = $("clipFadeOut").disabled = $("clipGain").disabled = true;
      return;
    }
    const { track, clip } = sel;
    $("dawClipTitle").textContent = `${track.name} (${fmtTc(clip.start)}–${fmtTc(clip.start + clip.duration)})`;
    $("clipFadeIn").disabled = $("clipFadeOut").disabled = $("clipGain").disabled = false;
    $("clipFadeIn").value = clip.fadeIn || 0;
    $("clipFadeOut").value = clip.fadeOut || 0;
    $("clipGain").value = clip.gain ?? 1;
    $("clipFadeInVal").textContent = (clip.fadeIn || 0).toFixed(1) + "s";
    $("clipFadeOutVal").textContent = (clip.fadeOut || 0).toFixed(1) + "s";
    $("clipGainVal").textContent = Math.round((clip.gain ?? 1) * 100) + "%";
  }

  function applyLiveTrackFx(tr) {
    if (!tr || !audioCtx) return;
    const tfx = tr.fx || defaultTrackFx();
    const now = audioCtx.currentTime;
    const r = (tfx.reverb || 0) / 100;
    for (const s of activeSources) {
      if (s.trackId !== tr.id) continue;
      try {
        s.eqLow.gain.setValueAtTime(tfx.low, now);
        s.eqMid.gain.setValueAtTime(tfx.mid, now);
        s.eqHigh.gain.setValueAtTime(tfx.high, now);
        s.trWet.gain.setValueAtTime(r, now);
        s.trDry.gain.setValueAtTime(1 - r * 0.35, now);
      } catch (_) {}
    }
  }

  /* ---------- HiDPI Retina timeline canvas ---------- */
  function autoValToY(y0, v) {
    const top = y0 + CLIP_HEAD_H + 8;
    const bot = y0 + TRACK_H - 8;
    const norm = Math.max(0, Math.min(1, v / 1.5));
    return bot - norm * (bot - top);
  }
  function yToAutoVal(y0, y) {
    const top = y0 + CLIP_HEAD_H + 8;
    const bot = y0 + TRACK_H - 8;
    const norm = Math.max(0, Math.min(1, (bot - y) / Math.max(1, bot - top)));
    return Math.round(norm * 1.5 * 100) / 100;
  }

  function drawTimeline() {
    const canvas = $("dawCanvas");
    const scroll = $("dawScroll");
    if (!canvas || !scroll) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const dur = Math.max(totalDuration() + 8, 20);
    const W = Math.max(scroll.clientWidth || 800, Math.ceil(dur * pxPerSec));
    const H = RULER_H + Math.max(1, tracks.length) * TRACK_H;

    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0a0a0d";
    ctx.fillRect(0, 0, W, H);

    // Ruler
    ctx.fillStyle = "#111116";
    ctx.fillRect(0, 0, W, RULER_H);
    ctx.strokeStyle = "#232329";
    ctx.beginPath(); ctx.moveTo(0, RULER_H - 0.5); ctx.lineTo(W, RULER_H - 0.5); ctx.stroke();

    const stepSec = pxPerSec >= 45 ? 1 : (pxPerSec >= 24 ? 2 : (pxPerSec >= 12 ? 5 : (pxPerSec >= 6 ? 10 : 20)));
    ctx.font = "10px ui-monospace, Menlo, monospace";
    for (let s = 0; s <= dur; s += stepSec) {
      const x = Math.round(s * pxPerSec) + 0.5;
      ctx.strokeStyle = "#17171d";
      ctx.beginPath(); ctx.moveTo(x, RULER_H); ctx.lineTo(x, H); ctx.stroke();
      ctx.strokeStyle = "#363642";
      ctx.beginPath(); ctx.moveTo(x, RULER_H - 6); ctx.lineTo(x, RULER_H); ctx.stroke();
      ctx.fillStyle = "#7a7a86";
      ctx.fillText(`${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`, x + 3, 13);
    }

    // Section & Chord Markers (from score.abc)
    if (showMarkers && markers.length) {
      markers.forEach((m, i) => {
        const mx = m.start * pxPerSec;
        const mw = Math.max(24, (m.end - m.start) * pxPerSec);
        ctx.strokeStyle = "rgba(216,161,92,0.22)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(mx + 0.5, RULER_H); ctx.lineTo(mx + 0.5, H); ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = i % 2 === 0 ? "rgba(216,161,92,0.22)" : "rgba(127,200,160,0.20)";
        ctx.fillRect(mx + 1, 18, mw - 2, 16);
        ctx.save();
        ctx.beginPath(); ctx.rect(mx + 3, 18, Math.max(0, mw - 6), 16); ctx.clip();
        ctx.fillStyle = i % 2 === 0 ? "#e8bc80" : "#9bdcb7";
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const chordStr = m.chords && m.chords.length ? " · " + m.chords.slice(0, 4).join(" ") : "";
        ctx.fillText(m.label.toUpperCase() + chordStr, mx + 5, 29);
        ctx.restore();
      });
    }

    // Tracks & clips
    tracks.forEach((tr, idx) => {
      const y0 = RULER_H + idx * TRACK_H;
      ctx.fillStyle = tr.id === selectedTrackId ? "rgba(216,161,92,0.035)" : "transparent";
      ctx.fillRect(0, y0, W, TRACK_H);
      ctx.strokeStyle = "#1d1d24";
      ctx.beginPath(); ctx.moveTo(0, y0 + TRACK_H - 0.5); ctx.lineTo(W, y0 + TRACK_H - 0.5); ctx.stroke();

      for (const c of tr.clips) {
        const cx = c.start * pxPerSec;
        const cw = Math.max(8, c.duration * pxPerSec);
        const cy = y0 + 5;
        const ch = TRACK_H - 10;
        const isSel = c.id === selectedClipId;

        ctx.fillStyle = tr.mute ? "#16161b" : "rgba(216,161,92,0.09)";
        ctx.fillRect(cx, cy, cw, ch);

        ctx.fillStyle = tr.mute ? "#222229" : (isSel ? tr.color : "rgba(216,161,92,0.26)");
        ctx.fillRect(cx, cy, cw, CLIP_HEAD_H);
        ctx.fillStyle = isSel && !tr.mute ? "#140e06" : "#d9d9e0";
        ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.save();
        ctx.beginPath(); ctx.rect(cx + 4, cy, Math.max(0, cw - 8), CLIP_HEAD_H); ctx.clip();
        ctx.fillText(tr.name, cx + 6, cy + 12);
        ctx.restore();

        const wy = cy + CLIP_HEAD_H, wh = ch - CLIP_HEAD_H;
        if (tr.peaks && tr.buffer) {
          const bufDur = tr.buffer.duration, totalBins = tr.peaks.length;
          const startBin = Math.floor((c.offset / bufDur) * totalBins);
          const endBin = Math.ceil(((c.offset + c.duration) / bufDur) * totalBins);
          const spanBins = Math.max(1, endBin - startBin);
          ctx.fillStyle = tr.mute ? "#44444e" : tr.color;
          ctx.globalAlpha = autoMode ? 0.45 : 1.0;
          const pxCount = Math.max(1, Math.floor(cw));
          for (let px = 1; px < pxCount - 1; px += 2) {
            const b = startBin + Math.floor((px / pxCount) * spanBins);
            const amp = tr.peaks[Math.min(totalBins - 1, Math.max(0, b))] || 0;
            const bh = Math.max(2, amp * (wh - 8));
            ctx.fillRect(cx + px, wy + (wh - bh) / 2, 1.4, bh);
          }
          ctx.globalAlpha = 1.0;
        }

        const fiW = Math.min(cw * 0.5, (c.fadeIn || 0) * pxPerSec);
        if (fiW > 1) {
          ctx.fillStyle = "rgba(10,10,13,0.52)";
          ctx.beginPath(); ctx.moveTo(cx, wy); ctx.lineTo(cx + fiW, wy); ctx.lineTo(cx, wy + wh); ctx.closePath(); ctx.fill();
        }
        const foW = Math.min(cw * 0.5, (c.fadeOut || 0) * pxPerSec);
        if (foW > 1) {
          ctx.fillStyle = "rgba(10,10,13,0.52)";
          ctx.beginPath(); ctx.moveTo(cx + cw, wy); ctx.lineTo(cx + cw - foW, wy); ctx.lineTo(cx + cw, wy + wh); ctx.closePath(); ctx.fill();
        }

        ctx.strokeStyle = isSel ? "#ffffff" : tr.color;
        ctx.lineWidth = isSel ? 1.5 : 1;
        ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1);
        ctx.lineWidth = 1;

        if (isSel && cw > 24 && !autoMode) {
          ctx.fillStyle = "#ffffff";
          ctx.beginPath(); ctx.arc(cx + fiW + 4, wy + 5, 3.5, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.arc(cx + cw - foW - 4, wy + 5, 3.5, 0, Math.PI * 2); ctx.fill();
        }
      }

      // Volume Automation Curve Overlay
      const pts = (tr.automation || []).slice().sort((a, b) => a.t - b.t);
      if (autoMode || pts.length) {
        ctx.strokeStyle = autoMode ? "#7fc8a0" : "rgba(127,200,160,0.45)";
        ctx.lineWidth = autoMode ? 2 : 1.2;
        ctx.beginPath();
        if (!pts.length) {
          const y1 = autoValToY(y0, 1.0);
          ctx.moveTo(0, y1); ctx.lineTo(W, y1);
        } else {
          ctx.moveTo(0, autoValToY(y0, pts[0].v));
          for (const pt of pts) ctx.lineTo(pt.t * pxPerSec, autoValToY(y0, pt.v));
          ctx.lineTo(W, autoValToY(y0, pts[pts.length - 1].v));
        }
        ctx.stroke();
        ctx.lineWidth = 1;
        if (autoMode) {
          for (const pt of pts) {
            ctx.fillStyle = "#7fc8a0";
            ctx.beginPath(); ctx.arc(pt.t * pxPerSec, autoValToY(y0, pt.v), 4.5, 0, Math.PI * 2); ctx.fill();
            ctx.strokeStyle = "#0a0a0d"; ctx.stroke();
          }
        }
      }
    });

    // Selection range highlight
    if (selRange && selRange.end > selRange.start) {
      const sx = selRange.start * pxPerSec, sw = (selRange.end - selRange.start) * pxPerSec;
      ctx.fillStyle = "rgba(127, 200, 160, 0.16)";
      ctx.fillRect(sx, RULER_H, sw, H - RULER_H);
      ctx.strokeStyle = "#7fc8a0";
      ctx.beginPath();
      ctx.moveTo(sx + 0.5, RULER_H); ctx.lineTo(sx + 0.5, H);
      ctx.moveTo(sx + sw - 0.5, RULER_H); ctx.lineTo(sx + sw - 0.5, H);
      ctx.stroke();
    }

    // Hover guide
    if (hoverSec !== null && !drag) {
      const hx = Math.round(hoverSec * pxPerSec) + 0.5;
      ctx.strokeStyle = "rgba(255,255,255,0.16)";
      ctx.beginPath(); ctx.moveTo(hx, RULER_H); ctx.lineTo(hx, H); ctx.stroke();
      ctx.fillStyle = "#1c1c24";
      ctx.fillRect(hx + 4, 2, 46, 15);
      ctx.fillStyle = "#d0d0d8";
      ctx.font = "10px ui-monospace, Menlo, monospace";
      ctx.fillText(fmtTc(hoverSec), hx + 7, 13);
    }

    // Playhead
    const phx = Math.round(playhead * pxPerSec) + 0.5;
    ctx.strokeStyle = mediaRec ? "rgba(224,123,106,0.4)" : "rgba(127,200,160,0.35)";
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(phx, RULER_H); ctx.lineTo(phx, H); ctx.stroke();
    ctx.strokeStyle = mediaRec ? "#e07b6a" : "#7fc8a0";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(phx, 0); ctx.lineTo(phx, H); ctx.stroke();
    ctx.fillStyle = mediaRec ? "#e07b6a" : "#7fc8a0";
    ctx.beginPath(); ctx.moveTo(phx - 5, 0); ctx.lineTo(phx + 5, 0); ctx.lineTo(phx, 8); ctx.closePath(); ctx.fill();
    ctx.lineWidth = 1;
  }

  /* ---------- smart cursor + automation hit-testing ---------- */
  function hitTest(x, y) {
    if (y < RULER_H) return { zone: "ruler" };
    const idx = Math.floor((y - RULER_H) / TRACK_H);
    const tr = tracks[idx];
    if (!tr) return { zone: "empty" };
    const y0 = RULER_H + idx * TRACK_H;
    const yInTr = y - y0;

    if (autoMode) {
      const pts = tr.automation || [];
      for (let i = 0; i < pts.length; i++) {
        const px = pts[i].t * pxPerSec, py = autoValToY(y0, pts[i].v);
        if (Math.hypot(x - px, y - py) <= 9) return { zone: "autoPt", track: tr, y0, pt: pts[i] };
      }
      return { zone: "autoAdd", track: tr, y0 };
    }

    for (const c of tr.clips) {
      const cx = c.start * pxPerSec, cw = Math.max(8, c.duration * pxPerSec);
      if (x >= cx - 6 && x <= cx + cw + 6 && yInTr >= 5 && yInTr <= TRACK_H - 5) {
        const fiX = cx + Math.min(cw * 0.5, (c.fadeIn || 0) * pxPerSec) + 4;
        const foX = cx + cw - Math.min(cw * 0.5, (c.fadeOut || 0) * pxPerSec) - 4;
        const wy = 5 + CLIP_HEAD_H;
        if (c.id === selectedClipId && Math.abs(yInTr - (wy + 5)) <= 9) {
          if (Math.abs(x - fiX) <= 8) return { zone: "fadeIn", track: tr, clip: c };
          if (Math.abs(x - foX) <= 8) return { zone: "fadeOut", track: tr, clip: c };
        }
        if (Math.abs(x - cx) <= 7) return { zone: "trimL", track: tr, clip: c };
        if (Math.abs(x - (cx + cw)) <= 7) return { zone: "trimR", track: tr, clip: c };
        if (yInTr <= 5 + CLIP_HEAD_H) return { zone: "move", track: tr, clip: c };
        return { zone: "body", track: tr, clip: c };
      }
    }
    return { zone: "track", track: tr };
  }

  const canvasEl = $("dawCanvas");
  canvasEl.onmousedown = (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const sec = Math.max(0, x / pxPerSec);
    const hit = hitTest(x, y);

    if (hit.zone === "ruler") {
      playhead = sec;
      drag = { kind: "scrub" };
      updateTimecode(); drawTimeline();
      if (isPlaying) startAudio();
      return;
    }

    if (hit.track) selectedTrackId = hit.track.id;
    if (hit.clip) selectedClipId = hit.clip.id;
    renderTrackHeaders(); syncClipBar();

    if (hit.zone === "autoPt") {
      pushUndo();
      drag = { kind: "auto", track: hit.track, y0: hit.y0, pt: hit.pt };
    } else if (hit.zone === "autoAdd") {
      pushUndo();
      const pt = { t: sec, v: yToAutoVal(hit.y0, y) };
      hit.track.automation = hit.track.automation || [];
      hit.track.automation.push(pt);
      drag = { kind: "auto", track: hit.track, y0: hit.y0, pt };
    } else if (hit.zone === "move") {
      pushUndo();
      drag = { kind: "move", clip: hit.clip, startSec: sec, origStart: hit.clip.start };
      canvasEl.style.cursor = "grabbing";
    } else if (hit.zone === "trimL") {
      pushUndo();
      drag = { kind: "trimL", clip: hit.clip, origStart: hit.clip.start, origOffset: hit.clip.offset, origDur: hit.clip.duration };
    } else if (hit.zone === "trimR") {
      pushUndo();
      drag = { kind: "trimR", clip: hit.clip, maxDur: hit.track.buffer.duration - hit.clip.offset };
    } else if (hit.zone === "fadeIn") {
      pushUndo(); drag = { kind: "fadeIn", clip: hit.clip };
    } else if (hit.zone === "fadeOut") {
      pushUndo(); drag = { kind: "fadeOut", clip: hit.clip };
    } else {
      playhead = sec;
      selRange = { start: sec, end: sec };
      drag = { kind: "select", anchor: sec };
      updateTimecode();
    }
    drawTimeline();
  };

  canvasEl.ondblclick = (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const hit = hitTest(x, y);
    if (hit.zone === "autoPt") {
      pushUndo();
      hit.track.automation = (hit.track.automation || []).filter(p => p !== hit.pt);
      drawTimeline();
      if (isPlaying) startAudio();
      return;
    }
    if (hit.clip && (hit.zone === "body" || hit.zone === "move")) {
      playhead = Math.max(0, x / pxPerSec);
      splitAtPlayhead();
    }
  };

  canvasEl.onmouseleave = () => { if (!drag) { hoverSec = null; drawTimeline(); } };

  window.addEventListener("mousemove", (e) => {
    const rect = canvasEl.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const sec = Math.max(0, x / pxPerSec);

    if (!drag) {
      if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {
        hoverSec = sec;
        const h = hitTest(x, y);
        canvasEl.style.cursor =
          h.zone === "autoPt" ? "ns-resize" :
          h.zone === "autoAdd" ? "cell" :
          h.zone === "move" ? "grab" :
          (h.zone === "trimL" || h.zone === "trimR" || h.zone === "fadeIn" || h.zone === "fadeOut") ? "ew-resize" :
          h.zone === "ruler" ? "pointer" : "crosshair";
        drawTimeline();
      }
      return;
    }

    if (drag.kind === "scrub") {
      playhead = sec; updateTimecode(); drawTimeline();
    } else if (drag.kind === "auto") {
      drag.pt.t = Math.max(0, sec);
      drag.pt.v = yToAutoVal(drag.y0, y);
      $("dawSelInfo").textContent = `Automation: ${fmtTc(drag.pt.t)} -> Vol ${Math.round(drag.pt.v * 100)}% (double-click titik untuk hapus)`;
      drawTimeline();
    } else if (drag.kind === "select") {
      selRange = { start: Math.min(drag.anchor, sec), end: Math.max(drag.anchor, sec) };
      $("dawSelInfo").textContent = selRange.end - selRange.start > 0.1
        ? `Seleksi: ${fmtTc(selRange.start)} – ${fmtTc(selRange.end)} (${(selRange.end - selRange.start).toFixed(1)}s)`
        : "Drag bar atas = pindah · pinggir = trim · titik sudut = fade · Cmd+Scroll = zoom";
      drawTimeline();
    } else if (drag.kind === "move") {
      drag.clip.start = snapTime(drag.origStart + (sec - drag.startSec), drag.clip.id);
      syncClipBar(); updateTimecode(); drawTimeline();
    } else if (drag.kind === "trimL") {
      const target = snapTime(sec, drag.clip.id);
      const ns = Math.max(Math.max(0, drag.origStart - drag.origOffset), Math.min(drag.origStart + drag.origDur - 0.2, target));
      const delta = ns - drag.origStart;
      drag.clip.start = ns; drag.clip.offset = drag.origOffset + delta; drag.clip.duration = drag.origDur - delta;
      syncClipBar(); updateTimecode(); drawTimeline();
    } else if (drag.kind === "trimR") {
      drag.clip.duration = Math.max(0.2, Math.min(drag.maxDur, snapTime(sec, drag.clip.id) - drag.clip.start));
      syncClipBar(); updateTimecode(); drawTimeline();
    } else if (drag.kind === "fadeIn") {
      drag.clip.fadeIn = Math.max(0, Math.min(drag.clip.duration * 0.5, sec - drag.clip.start));
      syncClipBar(); drawTimeline();
    } else if (drag.kind === "fadeOut") {
      drag.clip.fadeOut = Math.max(0, Math.min(drag.clip.duration * 0.5, (drag.clip.start + drag.clip.duration) - sec));
      syncClipBar(); drawTimeline();
    }
  });

  window.addEventListener("mouseup", () => {
    if (!drag) return;
    if (drag.kind === "select" && selRange && selRange.end - selRange.start < 0.08) {
      selRange = null; drawTimeline();
    }
    if (drag.kind !== "select" && drag.kind !== "scrub" && isPlaying) startAudio();
    drag = null;
    canvasEl.style.cursor = "crosshair";
  });

  $("dawScroll").addEventListener("wheel", (e) => {
    if (!(e.metaKey || e.ctrlKey)) return;
    e.preventDefault();
    const scroll = $("dawScroll");
    const rect = scroll.getBoundingClientRect();
    const anchorSec = (e.clientX - rect.left + scroll.scrollLeft) / pxPerSec;
    pxPerSec = Math.max(2, Math.min(140, pxPerSec * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
    $("dawZoomLabel").textContent = Math.round(pxPerSec * 10) + "%";
    drawTimeline();
    scroll.scrollLeft = Math.max(0, anchorSec * pxPerSec - (e.clientX - rect.left));
  }, { passive: false });

  // Drag & drop files
  const tlWrap = document.querySelector(".daw-timeline");
  ["dragenter", "dragover"].forEach(ev => tlWrap.addEventListener(ev, (e) => { e.preventDefault(); tlWrap.classList.add("drop-hot"); }));
  ["dragleave", "drop"].forEach(ev => tlWrap.addEventListener(ev, (e) => { e.preventDefault(); tlWrap.classList.remove("drop-hot"); }));
  tlWrap.addEventListener("drop", async (e) => { const f = e.dataTransfer?.files?.[0]; if (f) await addTrackFromFile(f); });

  async function persistTrackBlob(nameLabel, blob) {
    if (!song) return null;
    try {
      const qs = new URLSearchParams({ name: nameLabel });
      const res = await fetch(`/api/library/${encodeURIComponent(song.name)}/track-audio?${qs}`, {
        method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob,
      });
      const d = await res.json();
      return res.ok ? d.url : null;
    } catch (_) { return null; }
  }

  async function addTrackFromFile(file) {
    $("edStatus").textContent = `Menambahkan track "${file.name}"…`;
    try {
      const ctx = ensureAudioCtx();
      const buf = await ctx.decodeAudioData(await file.arrayBuffer());
      const label = file.name.replace(/\.[^.]+$/, "");
      const savedUrl = await persistTrackBlob(label + "-" + Date.now(), encodeWav16(buf));
      pushUndo();
      const tid = nextId(), cid = nextId();
      tracks.push({
        id: tid, name: label, sourceUrl: savedUrl,
        color: TRACK_COLORS[tracks.length % TRACK_COLORS.length],
        buffer: buf, peaks: buildPeaks(buf),
        volume: 0.9, pan: 0.0, mute: false, solo: false,
        fx: defaultTrackFx(), automation: [],
        clips: [{ id: cid, start: 0, offset: 0, duration: buf.duration, fadeIn: 0, fadeOut: 0, gain: 1.0 }],
      });
      selectedTrackId = tid; selectedClipId = cid;
      renderTrackHeaders(); syncClipBar(); updateTimecode(); drawTimeline();
      $("edStatus").textContent = `Track "${label}" ditambahkan!`;
    } catch (err) {
      $("edStatus").textContent = "Gagal membaca audio: " + (err.message || err);
    }
  }

  /* ---------- live mic recording ---------- */
  async function toggleRecord() {
    if (mediaRec) {
      mediaRec.stop();
      return;
    }
    if (!song) return;
    try {
      recStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      recChunks = [];
      recStartPos = playhead;
      mediaRec = new MediaRecorder(recStream);
      mediaRec.ondataavailable = (e) => { if (e.data.size > 0) recChunks.push(e.data); };
      mediaRec.onstop = async () => {
        const blob = new Blob(recChunks, { type: mediaRec.mimeType || "audio/webm" });
        recStream.getTracks().forEach(t => t.stop());
        recStream = null; mediaRec = null;
        $("dawRec").classList.remove("on");
        $("dawRec").textContent = "Rec";
        stopAudio();
        $("edStatus").textContent = "Memproses rekaman mic…";
        try {
          const ctx = ensureAudioCtx();
          const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
          recCount += 1;
          const label = `Mic Take ${recCount}`;
          const savedUrl = await persistTrackBlob(`mic-take-${Date.now()}`, encodeWav16(buf));
          pushUndo();
          const tid = nextId(), cid = nextId();
          tracks.push({
            id: tid, name: label, sourceUrl: savedUrl,
            color: TRACK_COLORS[tracks.length % TRACK_COLORS.length],
            buffer: buf, peaks: buildPeaks(buf),
            volume: 1.0, pan: 0.0, mute: false, solo: false,
            fx: defaultTrackFx(), automation: [],
            clips: [{ id: cid, start: recStartPos, offset: 0, duration: buf.duration, fadeIn: 0.05, fadeOut: 0.05, gain: 1.0 }],
          });
          selectedTrackId = tid; selectedClipId = cid;
          renderTrackHeaders(); syncClipBar(); updateTimecode(); drawTimeline();
          $("edStatus").textContent = `${label} berhasil direkam di ${fmtTc(recStartPos)}!`;
        } catch (err) {
          $("edStatus").textContent = "Gagal decode rekaman: " + (err.message || err);
        }
      };
      $("dawRec").classList.add("on");
      $("dawRec").textContent = "Stop Rec";
      $("edStatus").textContent = "Merekam dari Mic… klik Stop Rec jika selesai.";
      mediaRec.start();
      startAudio();
    } catch (err) {
      $("edStatus").textContent = "Izin mikrofon ditolak atau tidak tersedia: " + (err.message || err);
    }
  }

  /* ---------- split & pick stems (4 or 6 stems) ---------- */
  const STEM_DEFS = {
    htdemucs_6s: [
      ["vocals", "Vocals"], ["drums", "Drums"], ["bass", "Bass"],
      ["guitar", "Guitar"], ["piano", "Piano"], ["other", "Other"],
    ],
    htdemucs: [
      ["vocals", "Vocals"], ["drums", "Drums"], ["bass", "Bass"], ["other", "Instruments"],
    ],
  };
  let stemsCacheInfo = { htdemucs_6s: [], htdemucs: [] };
  let demucsReady = true;

  function renderStemsModalOptions() {
    const model = $("stemsModel").value;
    const defs = STEM_DEFS[model] || STEM_DEFS.htdemucs_6s;
    const cached = (stemsCacheInfo[model] || []).length === defs.length;
    if (!demucsReady) {
      $("stemsCacheBadge").innerHTML = `<span style="color:var(--accent)">Demucs belum terpasang di Mac ini (~300 MB). Klik tombol di bawah untuk install otomatis.</span>`;
      $("stemsGo").textContent = "Install Demucs Sekarang";
    } else {
      $("stemsCacheBadge").innerHTML = cached
        ? `<span style="color:var(--ok)">Sudah tersimpan di cache (load instan)</span>`
        : `<span>Belum dipisah: pertama kali akan memproses dengan Demucs lokal (20-45 detik)</span>`;
      $("stemsGo").textContent = cached ? "Load Stems Terpilih" : "Split & Load Stems";
    }
    $("stemsChecks").innerHTML = defs.map(([id, label]) => `
      <label style="margin:0;display:flex;align-items:center;gap:8px;padding:8px 10px;background:var(--panel2);border:1px solid var(--line);border-radius:8px;cursor:pointer;color:var(--text)">
        <input type="checkbox" class="stem-chk" value="${id}" checked style="width:auto;margin:0">
        <span>${label}</span>
      </label>
    `).join("");
  }

  async function openStemsModal() {
    if (!song) return;
    $("stemsModalStatus").textContent = "";
    try {
      const st = await api(`/api/library/${encodeURIComponent(song.name)}/stems`);
      demucsReady = !!st.ready;
      stemsCacheInfo = st.models || { htdemucs_6s: [], htdemucs: [] };
    } catch (_) {
      demucsReady = false;
      stemsCacheInfo = { htdemucs_6s: [], htdemucs: [] };
    }
    renderStemsModalOptions();
    $("stemsModal").classList.remove("hide");
  }

  async function runSplitStems() {
    if (!song) return;
    if (!demucsReady) {
      const btn = $("stemsGo");
      btn.disabled = true; btn.textContent = "Installing Demucs…";
      $("stemsModalStatus").textContent = "Mengunduh & memasang Demucs ke .stems-venv (~1–2 menit)…";
      try {
        const { job } = await api("/api/setup/install", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target: "demucs" }),
        });
        const waitDone = () => new Promise((resolve, reject) => {
          const tick = async () => {
            try {
              const j = await api(`/api/setup/jobs/${job.id}`);
              const last = (j.log || []).slice(-1)[0] || "";
              if (last) $("stemsModalStatus").textContent = last;
              if (j.state === "running") setTimeout(tick, 1500);
              else if (j.state === "done") resolve();
              else reject(new Error(j.error || "Install Demucs gagal"));
            } catch (err) { reject(err); }
          };
          tick();
        });
        await waitDone();
        demucsReady = true;
        renderStemsModalOptions();
        $("stemsModalStatus").textContent = "Demucs berhasil terpasang! Klik lagi untuk Split & Load Stems.";
      } catch (e) {
        $("stemsModalStatus").textContent = "Gagal install Demucs: " + (e.message || e);
      } finally {
        btn.disabled = false;
      }
      return;
    }
    const model = $("stemsModel").value;
    const selectedIds = Array.from(document.querySelectorAll(".stem-chk:checked")).map(el => el.value);
    if (!selectedIds.length) {
      $("stemsModalStatus").textContent = "Pilih minimal 1 stem untuk dimuat.";
      return;
    }
    const loadMode = $("stemsLoadMode").value;
    stopAudio();
    const btn = $("stemsGo"), old = btn.textContent;
    btn.disabled = true; btn.textContent = "Processing…";
    $("stemsModalStatus").textContent = "Memisahkan stems pakai Demucs lokal… mohon tunggu.";
    try {
      const r = await api(`/api/library/${encodeURIComponent(song.name)}/stems`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, force: false }),
      });
      const chosen = (r.stems || []).filter(s => selectedIds.includes(s.id));
      if (!chosen.length) throw new Error("Tidak ada stem terpilih yang dihasilkan");
      $("stemsModalStatus").textContent = `Memuat ${chosen.length} stem ke timeline…`;
      pushUndo();
      const baseIdx = loadMode === "append" ? tracks.length : 0;
      const loaded = [];
      for (let i = 0; i < chosen.length; i++) {
        const st = chosen[i];
        const buf = await decodeUrl(st.url + "?t=" + Date.now());
        const tid = nextId(), cid = nextId();
        loaded.push({
          id: tid, name: st.name, sourceUrl: st.url,
          color: TRACK_COLORS[(baseIdx + i) % TRACK_COLORS.length],
          buffer: buf, peaks: buildPeaks(buf),
          volume: 1.0, pan: 0.0, mute: false, solo: false,
          fx: defaultTrackFx(), automation: [],
          clips: [{ id: cid, start: 0, offset: 0, duration: buf.duration, fadeIn: 0, fadeOut: 0, gain: 1.0 }],
        });
      }
      tracks = loadMode === "append" ? tracks.concat(loaded) : loaded;
      selectedTrackId = loaded[0].id;
      selectedClipId = loaded[0].clips[0].id;
      playhead = 0; selRange = null;
      renderTrackHeaders(); syncClipBar(); fitZoom(); updateTimecode();
      $("stemsModal").classList.add("hide");
      $("edStatus").textContent = `${chosen.length} Stems (${model === "htdemucs_6s" ? "6-Stem" : "4-Stem"}) berhasil dimuat!`;
    } catch (e) {
      $("stemsModalStatus").textContent = "Gagal: " + (e.message || e);
    } finally {
      btn.disabled = false; btn.textContent = old;
    }
  }

  /* ---------- save & load DAW project ---------- */
  async function saveProject() {
    if (!song || !tracks.length) return;
    const btn = $("dawSaveProj"), old = btn.textContent;
    btn.disabled = true; btn.textContent = "Saving…";
    try {
      const payload = {
        version: 1,
        masterFx: readFx(),
        tracks: tracks.map(t => ({
          name: t.name,
          sourceUrl: t.sourceUrl || song.audio,
          color: t.color,
          volume: t.volume,
          pan: t.pan,
          mute: t.mute,
          solo: t.solo,
          fx: t.fx || defaultTrackFx(),
          automation: t.automation || [],
          clips: t.clips.map(c => ({ start: c.start, offset: c.offset, duration: c.duration, fadeIn: c.fadeIn, fadeOut: c.fadeOut, gain: c.gain })),
        })),
      };
      await api(`/api/library/${encodeURIComponent(song.name)}/project`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      $("edStatus").textContent = "Project DAW berhasil disimpan! Akan otomatis terbuka saat kamu kembali ke lagu ini.";
    } catch (e) {
      $("edStatus").textContent = "Gagal simpan project: " + (e.message || e);
    } finally {
      btn.disabled = false; btn.textContent = old;
    }
  }

  /* ---------- editing actions ---------- */
  function splitAtPlayhead() {
    const tr = getSelectedTrack();
    if (!tr) return;
    const idx = tr.clips.findIndex(c => playhead > c.start + 0.05 && playhead < c.start + c.duration - 0.05);
    if (idx === -1) return;
    pushUndo();
    const c = tr.clips[idx], leftDur = playhead - c.start, rightDur = c.duration - leftDur;
    const rightClip = { id: nextId(), start: playhead, offset: c.offset + leftDur, duration: rightDur, fadeIn: 0, fadeOut: c.fadeOut, gain: c.gain };
    c.duration = leftDur; c.fadeOut = 0;
    tr.clips.splice(idx + 1, 0, rightClip);
    selectedClipId = rightClip.id;
    syncClipBar(); drawTimeline();
    if (isPlaying) startAudio();
  }

  function cutSelection() {
    if (!selRange || selRange.end - selRange.start < 0.05) return;
    pushUndo();
    const s = selRange.start, e = selRange.end, cutLen = e - s;
    for (const tr of tracks) {
      const next = [];
      for (const c of tr.clips) {
        const cs = c.start, ce = c.start + c.duration;
        if (ce <= s) next.push(c);
        else if (cs >= e) next.push({ ...c, start: cs - cutLen });
        else {
          if (cs < s) next.push({ ...c, id: nextId(), duration: s - cs, fadeOut: 0 });
          if (ce > e) next.push({ ...c, id: nextId(), start: s, offset: c.offset + (e - cs), duration: ce - e, fadeIn: 0 });
        }
      }
      tr.clips = next;
    }
    playhead = s; selRange = null;
    syncClipBar(); updateTimecode(); drawTimeline();
    if (isPlaying) startAudio();
  }

  function trimToSelection() {
    if (!selRange || selRange.end - selRange.start < 0.1) return;
    pushUndo();
    const s = selRange.start, e = selRange.end;
    for (const tr of tracks) {
      const next = [];
      for (const c of tr.clips) {
        const cs = c.start, ce = c.start + c.duration;
        if (ce <= s || cs >= e) continue;
        const ns = Math.max(cs, s), ne = Math.min(ce, e);
        next.push({ ...c, id: nextId(), start: ns - s, offset: c.offset + (ns - cs), duration: ne - ns });
      }
      tr.clips = next;
    }
    playhead = 0; selRange = null;
    fitZoom(); syncClipBar(); updateTimecode(); drawTimeline();
    if (isPlaying) startAudio();
  }

  function duplicateClip() {
    const sel = getSelectedClip();
    if (!sel) return;
    pushUndo();
    const dup = { ...sel.clip, id: nextId(), start: sel.clip.start + sel.clip.duration };
    sel.track.clips.push(dup);
    selectedClipId = dup.id;
    syncClipBar(); updateTimecode(); drawTimeline();
  }

  function deleteSelectedClip() {
    const sel = getSelectedClip();
    if (!sel) return;
    pushUndo();
    sel.track.clips = sel.track.clips.filter(c => c.id !== sel.clip.id);
    selectedClipId = sel.track.clips[0]?.id || null;
    syncClipBar(); updateTimecode(); drawTimeline();
    if (isPlaying) startAudio();
  }

  function fitZoom() {
    const w = ($("dawScroll").clientWidth || 900) - 24;
    pxPerSec = Math.max(2, Math.min(80, w / Math.max(10, totalDuration())));
    $("dawZoomLabel").textContent = Math.round(pxPerSec * 10) + "%";
    drawTimeline();
  }

  /* ---------- offline WAV mixdown ---------- */
  function encodeWav16(buffer) {
    const numCh = buffer.numberOfChannels, sr = buffer.sampleRate, len = buffer.length;
    const dataBytes = len * numCh * 2;
    const ab = new ArrayBuffer(44 + dataBytes);
    const dv = new DataView(ab);
    const str = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
    str(0, "RIFF"); dv.setUint32(4, 36 + dataBytes, true); str(8, "WAVE");
    str(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
    dv.setUint16(22, numCh, true); dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * numCh * 2, true); dv.setUint16(32, numCh * 2, true);
    dv.setUint16(34, 16, true); str(36, "data"); dv.setUint32(40, dataBytes, true);
    const chs = [];
    for (let c = 0; c < numCh; c++) chs.push(buffer.getChannelData(c));
    let off = 44;
    for (let i = 0; i < len; i++) {
      for (let c = 0; c < numCh; c++) {
        const v = Math.max(-1, Math.min(1, chs[c][i]));
        dv.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
        off += 2;
      }
    }
    return new Blob([ab], { type: "audio/wav" });
  }

  async function renderOfflineMixdown() {
    const fx = readFx();
    const rate = Math.pow(2, fx.pitch / 12);
    const hasRev = fx.reverb > 0.01 || tracks.some(t => (t.fx?.reverb || 0) > 1);
    const outSec = Math.max(0.5, totalDuration() / rate + (hasRev ? 1.0 : 0.05));
    const sr = 48000;
    const offline = new OfflineAudioContext(2, Math.ceil(outSec * sr), sr);
    const ir = createImpulseResponse(offline, 1.25, 3.1);
    const chain = buildMasterChain(offline, ir);
    chain.output.connect(offline.destination);
    applyFxToChain(chain, fx, 0);
    scheduleTracks(offline, chain.input, 0, null, fx, ir);
    return encodeWav16(await offline.startRendering());
  }

  /* ---------- song loading ---------- */
  async function decodeUrl(url) {
    const ctx = ensureAudioCtx();
    const res = await fetch(url);
    if (!res.ok) throw new Error("Gagal memuat audio");
    return await ctx.decodeAudioData(await res.arrayBuffer());
  }

  async function selectSong(name) {
    stopAudio();
    const found = (window.libSongs || []).find(s => s.name === name && s.audio);
    song = found || null;
    $("edSongSelect").value = song ? song.name : "";
    if (!song) {
      $("edEmpty").classList.remove("hide");
      $("edWorkspace").classList.add("hide");
      return;
    }
    $("edEmpty").classList.add("hide");
    $("edWorkspace").classList.remove("hide");
    $("edStatus").textContent = "Memuat lagu, markers & waveform…";
    $("edRestore").classList.toggle("hide", !song.has_original);

    const pr = PRESETS.flat;
    $("edPreset").value = "flat";
    $("edPitch").value = pr.pitch; $("edComp").value = pr.comp;
    $("edLow").value = pr.low; $("edMid").value = pr.mid; $("edHigh").value = pr.high; $("edReverb").value = pr.reverb;
    syncFxLabels();
    syncSaveMode();

    // Load section/chord markers & check cached stems in parallel
    markers = [];
    api(`/api/library/${encodeURIComponent(song.name)}/markers`).then(m => {
      if (song && song.name === name) { markers = m.sections || []; drawTimeline(); }
    }).catch(() => {});
    api(`/api/library/${encodeURIComponent(song.name)}/stems`).then(st => {
      if (song && song.name === name) {
        stemsCacheInfo = st.models || { htdemucs_6s: [], htdemucs: [] };
        const hasAny = (stemsCacheInfo.htdemucs_6s?.length === 6) || (stemsCacheInfo.htdemucs?.length === 4);
        $("actStems").textContent = hasAny ? "Load Stems" : "Split / Load Stems";
      }
    }).catch(() => {});

    try {
      // Check if saved DAW project exists
      const projRes = await api(`/api/library/${encodeURIComponent(song.name)}/project`).catch(() => ({ exists: false }));
      if (projRes.exists && projRes.project && Array.isArray(projRes.project.tracks) && projRes.project.tracks.length) {
        const p = projRes.project;
        if (p.masterFx) {
          $("edPitch").value = p.masterFx.pitch ?? 0;
          $("edComp").value = p.masterFx.comp ?? 0;
          $("edLow").value = p.masterFx.low ?? 0;
          $("edMid").value = p.masterFx.mid ?? 0;
          $("edHigh").value = p.masterFx.high ?? 0;
          $("edReverb").value = Math.round((p.masterFx.reverb ?? 0) * 100);
          $("edPreset").value = "custom";
          syncFxLabels();
        }
        const loadedTracks = [];
        for (let i = 0; i < p.tracks.length; i++) {
          const td = p.tracks[i];
          const buf = await decodeUrl((td.sourceUrl || song.audio) + "?t=" + Date.now());
          loadedTracks.push({
            id: nextId(), name: td.name, sourceUrl: td.sourceUrl || song.audio,
            color: td.color || TRACK_COLORS[i % TRACK_COLORS.length],
            buffer: buf, peaks: buildPeaks(buf),
            volume: td.volume ?? 1, pan: td.pan ?? 0, mute: !!td.mute, solo: !!td.solo,
            fx: { ...defaultTrackFx(), ...(td.fx || {}) },
            automation: td.automation || [],
            clips: (td.clips || []).map(c => ({ id: nextId(), ...c })),
          });
        }
        tracks = loadedTracks;
        selectedTrackId = tracks[0].id;
        selectedClipId = tracks[0].clips[0]?.id || null;
        $("edStatus").textContent = "Project tersimpan berhasil dimuat!";
      } else {
        const buf = await decodeUrl(song.audio + "?t=" + Date.now());
        const cid = nextId(), tid = nextId();
        tracks = [{
          id: tid, name: (song.meta && song.meta.title) || song.name, sourceUrl: song.audio,
          color: TRACK_COLORS[0], buffer: buf, peaks: buildPeaks(buf),
          volume: 1.0, pan: 0.0, mute: false, solo: false,
          fx: defaultTrackFx(), automation: [],
          clips: [{ id: cid, start: 0, offset: 0, duration: buf.duration, fadeIn: 0, fadeOut: 0, gain: 1.0 }],
        }];
        selectedTrackId = tid; selectedClipId = cid;
        $("edStatus").textContent = "Siap! Tekan Spasi untuk Play · Split Stems · Rec mic · Automation.";
      }
      playhead = 0; selRange = null;
      undoStack = []; redoStack = [];
      syncUndoBtns();
      renderTrackHeaders(); syncClipBar(); fitZoom(); updateTimecode();
    } catch (e) {
      $("edStatus").textContent = "Error: " + (e.message || e);
    }
  }

  function syncSaveMode() {
    const isOw = $("edMode").value === "overwrite";
    $("edSuffixWrap").style.opacity = isOw ? "0.45" : "1";
    $("edSuffix").disabled = isOw;
    $("edRender").textContent = isOw ? "Save Mixdown (Overwrite Lagu Ini)" : "Save Mixdown (Mirror Baru)";
  }

  async function loadEditor(preselectName = null) {
    const { songs } = await api("/api/library");
    window.libSongs = songs || [];
    const audioSongs = window.libSongs.filter(s => s.audio);
    const sel = $("edSongSelect");
    const prev = preselectName || (song && song.name) || sel.value;
    sel.innerHTML = `<option value="">Pilih lagu dari Library</option>` + audioSongs.map(s => {
      const m = s.meta || {};
      const label = `${m.title || s.name}${m.artist ? " · " + m.artist : ""} (${fmtTime(s.audio_seconds)})`;
      return `<option value="${escHtml(s.name)}">${escHtml(label)}</option>`;
    }).join("");
    if (prev && audioSongs.some(s => s.name === prev)) await selectSong(prev);
    else if (audioSongs.length && !song) await selectSong(audioSongs[0].name);
    else if (!audioSongs.length) await selectSong("");
  }

  /* ---------- UI bindings ---------- */
  $("edSongSelect").onchange = () => selectSong($("edSongSelect").value);
  $("dawPlay").onclick = () => isPlaying ? stopAudio() : startAudio();
  $("dawStop").onclick = () => { if (mediaRec) mediaRec.stop(); stopAudio(); playhead = 0; updateTimecode(); drawTimeline(); };
  $("dawToStart").onclick = () => { playhead = 0; updateTimecode(); drawTimeline(); if (isPlaying) startAudio(); };
  $("dawRec").onclick = toggleRecord;
  $("dawLoop").onclick = () => { loopEnabled = !loopEnabled; $("dawLoop").classList.toggle("on", loopEnabled); };
  $("dawSnap").onclick = () => { snapEnabled = !snapEnabled; $("dawSnap").classList.toggle("on", snapEnabled); };
  $("dawAutoBtn").onclick = () => {
    autoMode = !autoMode;
    $("dawAutoBtn").classList.toggle("on", autoMode);
    $("dawSelInfo").textContent = autoMode
      ? "Mode Automation aktif: klik di track untuk tambah/drag titik volume · double-click titik untuk hapus"
      : "Drag bar atas = pindah · pinggir = trim · titik sudut = fade · Cmd+Scroll = zoom";
    drawTimeline();
  };
  $("dawMarkBtn").onclick = () => { showMarkers = !showMarkers; $("dawMarkBtn").classList.toggle("on", showMarkers); drawTimeline(); };
  $("dawSaveProj").onclick = saveProject;
  $("dawUndo").onclick = () => { if (!undoStack.length) return; redoStack.push(cloneState()); restoreState(undoStack.pop()); };
  $("dawRedo").onclick = () => { if (!redoStack.length) return; undoStack.push(cloneState()); restoreState(redoStack.pop()); };

  $("actStems").onclick = openStemsModal;
  $("stemsClose").onclick = $("stemsCancel").onclick = () => $("stemsModal").classList.add("hide");
  $("stemsModal").onclick = (e) => { if (e.target === $("stemsModal")) $("stemsModal").classList.add("hide"); };
  $("stemsModel").onchange = renderStemsModalOptions;
  $("stemsSelAll").onclick = () => document.querySelectorAll(".stem-chk").forEach(c => { c.checked = true; });
  $("stemsSelNone").onclick = () => document.querySelectorAll(".stem-chk").forEach(c => { c.checked = false; });
  $("stemsGo").onclick = runSplitStems;
  $("actSplit").onclick = splitAtPlayhead;
  $("actDeleteSel").onclick = cutSelection;
  $("actTrimSel").onclick = trimToSelection;
  $("actDupClip").onclick = duplicateClip;
  $("actDelClip").onclick = deleteSelectedClip;

  $("actAddTrack").onclick = () => $("dawFileIn").click();
  $("dawFileIn").onchange = async (e) => { const f = e.target.files[0]; if (f) await addTrackFromFile(f); $("dawFileIn").value = ""; };

  $("dawZoomIn").onclick = () => { pxPerSec = Math.min(140, pxPerSec * 1.4); $("dawZoomLabel").textContent = Math.round(pxPerSec * 10) + "%"; drawTimeline(); };
  $("dawZoomOut").onclick = () => { pxPerSec = Math.max(2, pxPerSec / 1.4); $("dawZoomLabel").textContent = Math.round(pxPerSec * 10) + "%"; drawTimeline(); };
  $("dawZoomFit").onclick = fitZoom;

  $("clipFadeIn").oninput = () => { const s = getSelectedClip(); if (!s) return; s.clip.fadeIn = parseFloat($("clipFadeIn").value); $("clipFadeInVal").textContent = s.clip.fadeIn.toFixed(1) + "s"; drawTimeline(); };
  $("clipFadeOut").oninput = () => { const s = getSelectedClip(); if (!s) return; s.clip.fadeOut = parseFloat($("clipFadeOut").value); $("clipFadeOutVal").textContent = s.clip.fadeOut.toFixed(1) + "s"; drawTimeline(); };
  $("clipGain").oninput = () => { const s = getSelectedClip(); if (!s) return; s.clip.gain = parseFloat($("clipGain").value); $("clipGainVal").textContent = Math.round(s.clip.gain * 100) + "%"; };

  // Per-track FX live bindings
  [["trEqLow","low","dB"], ["trEqMid","mid","dB"], ["trEqHigh","high","dB"], ["trRev","reverb","%"]].forEach(([id, key, unit]) => {
    $(id).oninput = () => {
      const tr = getSelectedTrack(); if (!tr) return;
      tr.fx = tr.fx || defaultTrackFx();
      const v = parseFloat($(id).value);
      tr.fx[key] = v;
      $(id + "Val").textContent = (key !== "reverb" && v >= 0 ? "+" : "") + v + unit;
      applyLiveTrackFx(tr);
    };
  });

  $("edPreset").onchange = () => {
    const pr = PRESETS[$("edPreset").value];
    if (!pr) return;
    $("edPitch").value = pr.pitch; $("edComp").value = pr.comp;
    $("edLow").value = pr.low; $("edMid").value = pr.mid; $("edHigh").value = pr.high; $("edReverb").value = pr.reverb;
    syncFxLabels();
  };
  ["edPitch", "edComp", "edLow", "edMid", "edHigh", "edReverb"].forEach(id => {
    $(id).oninput = () => { $("edPreset").value = "custom"; syncFxLabels(); };
  });
  $("edFxBypass").onclick = () => {
    fxBypass = !fxBypass;
    $("edFxBypass").textContent = fxBypass ? "FX: BYPASS" : "FX: ON";
    $("edFxBypass").classList.toggle("on", !fxBypass);
    syncFxLabels();
  };
  $("edFxBypass").classList.add("on");
  $("edMode").onchange = syncSaveMode;

  $("edRender").onclick = async () => {
    if (!song || !tracks.length) return;
    stopAudio();
    const btn = $("edRender"), mode = $("edMode").value;
    btn.disabled = true; btn.textContent = "Mixing Down…";
    $("edStatus").textContent = "Merender mixdown multi-track + per-track FX + automation (48 kHz)…";
    try {
      const wavBlob = await renderOfflineMixdown();
      $("edStatus").textContent = "Menyimpan FLAC, WAV & MP3 ke server…";
      const qs = new URLSearchParams({
        mode, suffix: $("edSuffix").value.trim() || "edit", loudnorm: $("edLoudnorm").checked ? "1" : "0",
      });
      const res = await fetch(`/api/library/${encodeURIComponent(song.name)}/save-edit?${qs}`, {
        method: "POST", headers: { "Content-Type": "audio/wav" }, body: wavBlob,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      await loadEditor(data.name);
      $("edStatus").textContent = mode === "overwrite"
        ? `Berhasil disimpan ke ${data.name}! (Backup asli: audio.original.flac)`
        : `Mixdown mirror baru tersimpan: ${data.name}`;
    } catch (e) {
      $("edStatus").textContent = "Gagal save mixdown: " + (e.message || e);
    } finally {
      btn.disabled = false; syncSaveMode();
    }
  };

  $("edRestore").onclick = async () => {
    if (!song || !song.has_original) return;
    stopAudio();
    const btn = $("edRestore"), old = btn.textContent;
    btn.disabled = true; btn.textContent = "Restoring…";
    try {
      await api(`/api/library/${encodeURIComponent(song.name)}/restore`, { method: "POST" });
      await loadEditor(song.name);
      $("edStatus").textContent = "Audio original berhasil dikembalikan!";
    } catch (e) {
      $("edStatus").textContent = e.message || "Gagal restore";
    } finally { btn.disabled = false; btn.textContent = old; }
  };

  $("edExpWav").onclick = async () => { if (!song) return; const r = await api(`/api/library/${encodeURIComponent(song.name)}/wav`, { method: "POST" }); triggerDownload(r.wav, r.filename || `${song.name}.wav`); };
  $("edExpMp3").onclick = async () => { if (!song) return; const r = await api(`/api/library/${encodeURIComponent(song.name)}/mp3`, { method: "POST" }); triggerDownload(r.mp3, r.filename || `${song.name}.mp3`); };
  $("edExpMp4").onclick = async () => {
    if (!song) return;
    const btn = $("edExpMp4"), old = btn.textContent; btn.textContent = "Rendering MP4…";
    try { const r = await api(`/api/library/${encodeURIComponent(song.name)}/mp4`, { method: "POST" }); triggerDownload(r.mp4, r.filename || `${song.name}.mp4`); }
    finally { btn.textContent = old; }
  };
  $("edExpFinder").onclick = () => { if (song) api(`/api/library/${encodeURIComponent(song.name)}/reveal`, { method: "POST" }); };

  window.addEventListener("keydown", (e) => {
    if ($("view-editor").classList.contains("hide")) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); isPlaying ? stopAudio() : startAudio(); }
    else if (e.key === "s" || e.key === "S") { e.preventDefault(); splitAtPlayhead(); }
    else if (e.key === "d" || e.key === "D") { e.preventDefault(); duplicateClip(); }
    else if (e.key === "Delete" || e.key === "Backspace") { if (selRange) { e.preventDefault(); cutSelection(); } }
    else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) $("dawRedo").click(); else $("dawUndo").click();
    }
  });

  window.loadEditor = loadEditor;
  window.openInEditor = (name) => { switchView("editor", true); loadEditor(name); };
  if (!$("view-editor").classList.contains("hide")) loadEditor();
})();
